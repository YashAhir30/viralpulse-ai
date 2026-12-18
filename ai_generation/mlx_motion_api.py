import json
import time
import re
import os
import signal
import hmac
import hashlib
import shutil
import socket
import subprocess
import threading

from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from fastapi import BackgroundTasks
from pydantic import BaseModel

from mlx_visual_quality import check_video


ROOT = Path.home() / "viralpulse-ai"
FASTVIDEO = ROOT / "FastVideo"

PYTHON = FASTVIDEO / ".venv/bin/python"

MODEL = FASTVIDEO / "FastMetal-1.3B-QAD"

SCRIPT = FASTVIDEO / (
    "examples/inference/basic/"
    "mlx_wan_prompt_to_video.py"
)

JOBS = ROOT / "media/mlx_jobs"
JOBS.mkdir(parents=True, exist_ok=True)

API_KEY = (
    ROOT / "ai_generation/motion_api.key"
).read_text().strip()

if not API_KEY:
    raise RuntimeError("API_KEY_MISSING")

app = FastAPI(title="ViralPulse MLX Motion API")

lock = threading.RLock()
active_project = None

WIDTH = int(os.environ.get("VP_MLX_WIDTH", "352"))
HEIGHT = int(os.environ.get("VP_MLX_HEIGHT", "624"))

if (WIDTH, HEIGHT) not in [(352, 624), (256, 448)]:
    raise RuntimeError("UNSUPPORTED_GENERATION_PROFILE")
FRAMES = 49
FPS = 16
MAX_RETRIES = 2


class ProjectRequest(BaseModel):
    project_id: str
    project: dict
    pilot: bool = False


def authorize(key):

    if not hmac.compare_digest(
        key or "", API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="INVALID_API_KEY"
        )


def validate_id(project_id):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", project_id
    ):
        raise HTTPException(
            400, "INVALID_PROJECT_ID"
        )


def save_job(job):

    job["updated_at"] = time.time()

    path = JOBS / (
        job["project_id"] + ".json"
    )

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(job, indent=2)
    )

    temp.replace(path)


def load_job(project_id):

    path = JOBS / (project_id + ".json")

    if not path.exists():
        return None

    job = json.loads(path.read_text())

    if (
        job["status"] in ["QUEUED", "GENERATING"]
        and active_project != project_id
    ):
        job["status"] = "INTERRUPTED"
        save_job(job)

    return job


def resources():

    free = shutil.disk_usage(ROOT).free / 1024**3

    pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n",
         "kern.memorystatus_vm_pressure_level"],
        text=True,
        timeout=10
    ).strip()

    thermal = subprocess.check_output(
        ["/usr/bin/osascript", "-l",
         "JavaScript", "-e",
         'ObjC.import("Foundation"); String($.NSProcessInfo.processInfo.thermalState)'],
        text=True,
        timeout=10
    ).strip()

    return {
        "free_storage_gib": round(free, 2),
        "memory_pressure": int(pressure),
        "thermal_state": int(thermal)
    }


def preflight():

    state = resources()

    if (
        state["free_storage_gib"] < 10
        or state["memory_pressure"] != 1
        or state["thermal_state"] != 0
    ):
        raise RuntimeError(
            "RESOURCE_PAUSED: " + str(state)
        )

    for port in [8188, 8189]:

        with socket.socket() as s:

            s.settimeout(2)

            if s.connect_ex(
                ("127.0.0.1", port)
            ) == 0:
                raise RuntimeError(
                    "COMFYUI_RUNNING"
                )

    return state


def stop_process(process):

    if process.poll() is not None:
        return

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    try:
        process.wait(timeout=10)

    except subprocess.TimeoutExpired:

        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def generate_scene(scene, folder, number, seed, attempt):

    preflight()

    video = folder / (
        f"scene_{number:02d}_attempt_{attempt}.mp4"
    )

    metrics = video.with_suffix(".json")
    logfile = video.with_suffix(".log")

    prompt = (
        scene["image_prompt"] + ". "
        + scene["motion_prompt"]
    )

    command = [
        "/usr/bin/caffeinate", "-i",
        str(PYTHON), "-u", str(ROOT / "ai_generation/mlx_scene_runner.py"),
        "--model-root", str(MODEL),
        "--mlx-checkpoint", str(MODEL),
        "--height", str(HEIGHT),
        "--width", str(WIDTH),
        "--num-frames", str(FRAMES),
        "--num-inference-steps", "3",
        "--fps", str(FPS),
        "--seed", str(seed),
        "--prompt-encode-mode", "subprocess",
        "--prompt", prompt,
        "--output-path", str(video),
        "--metrics-json", str(metrics)
    ]

    started = time.monotonic()

    with logfile.open("w") as log:

        process = subprocess.Popen(
            command,
            cwd=FASTVIDEO,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

        try:

            while process.poll() is None:

                try:
                    process.wait(timeout=10)
                    break

                except subprocess.TimeoutExpired:
                    pass

                state = resources()

                if (
                    state["free_storage_gib"] < 10
                    or state["memory_pressure"] != 1
                    or state["thermal_state"] >= 2
                ):
                    raise RuntimeError(
                        "RESOURCE_PAUSED: "
                        + str(state)
                    )

                if time.monotonic() - started > 900:
                    raise RuntimeError(
                        "GENERATION_TIMEOUT"
                    )

        finally:
            stop_process(process)

    if process.returncode != 0:
        raise RuntimeError(
            "GENERATION_ERROR: " + str(logfile)
        )

    quality = check_video(video)

    if (
        quality.get("frames") != FRAMES
        or abs(quality.get("fps", 0) - FPS) > 0.1
    ):
        quality["basic_visual_passed"] = False
        quality.setdefault("issues", []).append(
            "UNEXPECTED_VIDEO_FORMAT"
        )

    return {
        "scene_number": number,
        "attempt": attempt,
        "seed": seed,
        "video_path": "/files/" + str(
            video.relative_to(ROOT / "media")
        ),
        "local_video_path": str(video),
        "metrics_path": str(metrics),
        "quality": quality,
        "generated_frames": quality.get("frames"),
        "generated_duration_seconds": quality.get(
            "duration_seconds"
        ),
        "generation_seconds": round(
            time.monotonic() - started, 2
        )
    }



def wait_for_resources(job):

    deadline = time.monotonic() + 900

    while True:

        try:

            state = preflight()

            job["stage"] = "GENERATING_SCENE"
            job["resource_state"] = state
            job.pop("cooling_reason", None)

            save_job(job)

            return state

        except RuntimeError as error:

            if not str(error).startswith(
                "RESOURCE_PAUSED"
            ):
                raise

            job["stage"] = "COOLING_DOWN"
            job["cooling_reason"] = str(error)

            save_job(job)

            if time.monotonic() >= deadline:

                raise RuntimeError(
                    "RESOURCE_PAUSED: "
                    "COOLDOWN_LIMIT_REACHED"
                )

            print(
                "ADAPTIVE_COOLDOWN:",
                job["project_id"],
                str(error),
                flush=True
            )

            time.sleep(15)


def validate_saved_scenes(job):

    folder = (
        JOBS / job["project_id"]
    ).resolve()

    for number, scene in enumerate(
        job["generated_scenes"], 1
    ):

        if scene.get("scene_number") != number:
            raise RuntimeError("INVALID_SCENE_ORDER")

        path = Path(
            scene["local_video_path"]
        ).resolve()

        if not path.is_relative_to(folder):
            raise RuntimeError("INVALID_VIDEO_PATH")

        if not path.is_file():
            raise RuntimeError("SAVED_VIDEO_MISSING")

        quality = check_video(path)

        if (
            not quality.get("basic_visual_passed")
            or quality.get("frames") != FRAMES
            or abs(
                quality.get("fps", 0) - FPS
            ) > 0.1
        ):
            raise RuntimeError(
                f"SAVED_SCENE_{number}_INVALID"
            )

        scene["quality"] = quality

        print(
            "EXISTING_SCENE_REVALIDATED:",
            number,
            flush=True
        )

    save_job(job)


def run_project(job):

    global active_project

    try:

        job["status"] = "GENERATING"
        save_job(job)

        folder = JOBS / job["project_id"]
        folder.mkdir(exist_ok=True)

        validate_saved_scenes(job)

        completed = len(job["generated_scenes"])

        for number, scene in enumerate(
            job["project"]["scenes"][completed:],
            completed + 1
        ):

            job["current_scene"] = number
            save_job(job)

            accepted = False

            previous_attempts = [
                a for a in job["attempts"]
                if a["scene_number"] == number
            ]

            attempt = max(
                [a["attempt"] for a in previous_attempts],
                default=0
            )

            for trial in range(
                len(previous_attempts),
                MAX_RETRIES + 1
            ):

                wait_for_resources(job)

                attempt += 1

                while any(
                    folder.glob(
                        f"scene_{number:02d}_attempt_{attempt}.*"
                    )
                ):
                    attempt += 1

                seed = (
                    int(scene.get("seed", 123456))
                    + (attempt - 1) * 1009
                ) % (2**32)

                result = generate_scene(
                    scene, folder,
                    number, seed, attempt
                )

                job["attempts"].append(result)

                if result["quality"].get(
                    "basic_visual_passed"
                ):

                    job["generated_scenes"].append({
                        **scene,
                        **result,
                        "status": "SCENE_GENERATED"
                    })

                    accepted = True
                    save_job(job)
                    break

                save_job(job)

                if trial < MAX_RETRIES:
                    time.sleep(15)

            if not accepted:
                raise RuntimeError(
                    f"SCENE_{number}_QUALITY_FAILED"
                )

            if number < len(
                job["project"]["scenes"]
            ):
                time.sleep(20)

        job["status"] = (
            "PILOT_PASSED"
            if job["pilot"]
            else "PROJECT_GENERATED"
        )

    except Exception as error:

        job["error"] = str(error)

        job["status"] = (
            "RESOURCE_PAUSED"
            if str(error).startswith("RESOURCE_PAUSED")
            else "GENERATION_FAILED"
        )

    finally:

        job["stage"] = job["status"]
        job["publishing_eligible"] = False
        job["semantic_quality_verified"] = False

        with lock:
            save_job(job)
            active_project = None


@app.get("/health")
def health():

    return {
        "status": "MLX_MOTION_API_READY",
        "provider": "FastMetal-1.3B-QAD",
        "model_available": MODEL.is_dir(),
        "script_available": SCRIPT.is_file(),
        "low_memory_encoder_enabled": True,
        "scene_runner_available": (ROOT / "ai_generation/mlx_scene_runner.py").is_file(),
        "width": WIDTH,
        "height": HEIGHT,
        "frames": FRAMES,
        "fps": FPS,
        "active_project": active_project,
        "max_parallel_projects": 1,
        "max_retries": MAX_RETRIES,
        "adaptive_cooling_enabled": True,
        "resume_supported": True,
        "publishing_eligible": False
    }


@app.post("/generate")
def submit(
    request: ProjectRequest,
    background: BackgroundTasks,
    x_api_key: str = Header(default="")
):

    global active_project

    authorize(x_api_key)

    project_id = request.project_id

    validate_id(project_id)

    scenes = request.project.get("scenes", [])

    required_count = 1 if request.pilot else 5

    if (
        not isinstance(scenes, list)
        or len(scenes) != required_count
    ):
        raise HTTPException(
            400,
            f"EXPECTED_{required_count}_SCENES"
        )

    for scene in scenes:

        if not isinstance(scene, dict):
            raise HTTPException(400, "INVALID_SCENE")

        for field in ["image_prompt", "motion_prompt"]:

            value = scene.get(field)

            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                raise HTTPException(
                    400, f"MISSING_{field.upper()}"
                )

        if scene.get("duration_seconds") != 3:
            raise HTTPException(
                400, "SCENE_DURATION_MUST_BE_3"
            )

        if not isinstance(scene.get("seed", 123456), int):
            raise HTTPException(400, "INVALID_SEED")

    if not request.pilot and (
        request.project.get("story_valid") is not True
    ):
        raise HTTPException(400, "STORY_NOT_VALIDATED")

    fingerprint = hashlib.sha256(
        json.dumps(
            request.model_dump(),
            sort_keys=True
        ).encode()
    ).hexdigest()

    with lock:

        previous = load_job(project_id)

        if previous:

            if previous["fingerprint"] != fingerprint:
                raise HTTPException(
                    409, "PROJECT_ID_ALREADY_USED"
                )

            return previous

        if active_project is not None:
            raise HTTPException(409, "ENGINE_BUSY")

        try:
            preflight()
        except Exception as error:
            raise HTTPException(503, str(error))

        job = {
            "project_id": project_id,
            "fingerprint": fingerprint,
            "project": request.project,
            "pilot": request.pilot,
            "status": "QUEUED",
            "provider": "FastMetal-1.3B-QAD",
            "generation_profile": "BENCHMARK",
            "generated_scenes": [],
            "attempts": [],
            "publishing_eligible": False,
            "semantic_quality_verified": False
        }

        save_job(job)

        active_project = project_id

        background.add_task(run_project, job)

        return job


@app.get("/status/{project_id}")
def status(
    project_id: str,
    x_api_key: str = Header(default="")
):

    authorize(x_api_key)
    validate_id(project_id)

    with lock:
        job = load_job(project_id)

    if job is None:
        raise HTTPException(
            404, "PROJECT_NOT_FOUND"
        )

    return job


@app.post("/resume/{project_id}")
def resume_project(
    project_id: str,
    background: BackgroundTasks,
    x_api_key: str = Header(default="")
):

    global active_project

    authorize(x_api_key)
    validate_id(project_id)

    with lock:

        if active_project is not None:
            raise HTTPException(409, "ENGINE_BUSY")

        job = load_job(project_id)

        if job is None:
            raise HTTPException(
                404, "PROJECT_NOT_FOUND"
            )

        if job["status"] != "RESOURCE_PAUSED":
            raise HTTPException(
                409, "PROJECT_NOT_RESUMABLE"
            )

        if len(job["generated_scenes"]) >= len(
            job["project"]["scenes"]
        ):
            raise HTTPException(
                409, "PROJECT_ALREADY_COMPLETE"
            )

        job.pop("error", None)

        job["status"] = "QUEUED"
        job["stage"] = "RESUMING"
        job["resume_count"] = (
            job.get("resume_count", 0) + 1
        )

        save_job(job)

        active_project = project_id

        background.add_task(run_project, job)

        return job
