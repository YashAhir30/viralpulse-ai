import json
import time
import re
import secrets
import hashlib
import threading

from pathlib import Path
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel

from motion_generator import request_json

from resource_guard import (
    guarded_generate_motion_video
    as generate_motion_video
)


app = FastAPI(title="ViralPulse AI Motion API")

ROOT = Path.home() / "viralpulse-ai"

JOBS = ROOT / "media" / "motion_jobs"

JOBS.mkdir(parents=True, exist_ok=True)

API_KEY = (
    Path(__file__).parent / "motion_api.key"
).read_text().strip()

lock = threading.RLock()

active_job = None


class ProjectRequest(BaseModel):

    project_id: str

    project: dict


def authorize(key):

    if not secrets.compare_digest(
        key or "", API_KEY
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )


def job_path(project_id):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}",
        project_id
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid project ID"
        )

    return JOBS / f"{project_id}.json"


def save_job(project_id, data):

    path = job_path(project_id)

    temporary = path.with_suffix(".tmp")

    with lock:

        data["updated_at"] = time.time()

        temporary.write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        temporary.replace(path)


def load_job(project_id):

    path = job_path(project_id)

    with lock:

        if not path.is_file():

            raise HTTPException(
                status_code=404,
                detail="Project not found"
            )

        job = json.loads(
            path.read_text(encoding="utf-8")
        )

        if (
            job["status"] in [
                "QUEUED", "GENERATING"
            ]
            and active_job != project_id
        ):

            job["status"] = "GENERATION_INTERRUPTED"

            job["error"] = (
                "Server restarted during generation. "
                "Check ComfyUI queue."
            )

            save_job(project_id, job)

        return job


def generate_project(project_id):

    global active_job

    job = load_job(project_id)

    try:

        job["status"] = "GENERATING"

        save_job(project_id, job)

        scenes = job["project"]["scenes"]

        for scene in scenes:

            job["current_scene"] = (
                scene["scene_number"]
            )

            save_job(project_id, job)

            print(
                f"Generating {project_id} "
                f"scene {scene['scene_number']}",
                flush=True
            )

            result = generate_motion_video(

                image_prompt=scene["image_prompt"],

                motion_prompt=scene["motion_prompt"],

                negative_prompt=scene.get(
                    "negative_prompt", ""
                ),

                seed=int(scene["seed"])

            )

            if result.get("status") != (
                "AI_MOTION_VIDEO_GENERATED"
            ):

                raise RuntimeError(
                    "Motion generation failed"
                )

            job["generated_scenes"].append({

                **scene,

                "video_path":
                    result["video_path"],

                "generated_duration_seconds":
                    result["duration_seconds"],

                "generated_frames":
                    result["generated_frames"],

                "generation_seconds":
                    result["generation_seconds"],

                "actual_seed":
                    result["seed"],

                "status": "SCENE_GENERATED"

            })

            job["completed_scenes"] = len(
                job["generated_scenes"]
            )

            job["progress"] = round(

                job["completed_scenes"]
                / len(scenes) * 100,

                2

            )

            save_job(project_id, job)

            print(
                "Project progress:",
                job["progress"],
                "%",
                flush=True
            )

        job["status"] = "PROJECT_GENERATED"

        job["progress"] = 100

    except Exception as error:

        job["status"] = "GENERATION_FAILED"

        job["error"] = str(error)

        print(
            "GENERATION_FAILED:",
            str(error),
            flush=True
        )

    finally:

        job["publishing_status"] = "BLOCKED"

        with lock:

            try:

                save_job(project_id, job)

            finally:

                active_job = None


@app.get("/health")
def health():

    return {

        "status": "MOTION_API_READY",

        "provider": "AnimateDiff",

        "generation_profile": "BENCHMARK",

        "max_parallel_projects": 1,

        "active_project": active_job

    }


@app.post("/generate")
def generate(

    request: ProjectRequest,

    x_api_key: str = Header(default="")

):

    global active_job

    authorize(x_api_key)

    project_id = request.project_id

    project = request.project

    path = job_path(project_id)

    fingerprint = hashlib.sha256(

        json.dumps(
            project,
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")

    ).hexdigest()

    with lock:

        if path.exists():

            existing = load_job(project_id)

            if existing["fingerprint"] != fingerprint:

                raise HTTPException(
                    status_code=409,
                    detail="Project ID already used"
                )

            return {

                "project_id": project_id,

                "status": existing["status"],

                "duplicate_request": True

            }

        if active_job is not None:

            raise HTTPException(
                status_code=409,
                detail="Another project is running"
            )

        if project.get("story_valid") is not True:

            raise HTTPException(
                status_code=400,
                detail="Story not approved"
            )

        if project.get("project_id") != project_id:

            raise HTTPException(
                status_code=400,
                detail="Project ID mismatch"
            )

        scenes = project.get("scenes", [])

        if not isinstance(scenes, list) or len(scenes) != 5:

            raise HTTPException(
                status_code=400,
                detail="Exactly five scenes required"
            )

        for index, scene in enumerate(scenes, 1):

            if (
                not isinstance(scene, dict)
                or scene.get("scene_number") != index
                or not scene.get("image_prompt")
                or not scene.get("motion_prompt")
                or not isinstance(scene.get("seed"), int)
            ):

                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid scene {index}"
                )

        # Avoid overlapping with an existing
        # ComfyUI generation request.

        try:

            queue = request_json("/queue")

        except Exception as error:

            raise HTTPException(
                status_code=503,
                detail="ComfyUI unavailable: " + str(error)
            )

        if (
            queue.get("queue_running")
            or queue.get("queue_pending")
        ):

            raise HTTPException(
                status_code=409,
                detail="ComfyUI is busy"
            )

        job = {

            "project_id": project_id,

            "fingerprint": fingerprint,

            "project": project,

            "status": "QUEUED",

            "generation_profile": "BENCHMARK",

            "total_scenes": len(scenes),

            "completed_scenes": 0,

            "current_scene": 0,

            "progress": 0,

            "generated_scenes": [],

            "publishing_status": "BLOCKED"

        }

        save_job(project_id, job)

        active_job = project_id

        worker = threading.Thread(

            target=generate_project,

            args=(project_id,),

            daemon=True

        )

        worker.start()

    return {

        "project_id": project_id,

        "status": "QUEUED",

        "duplicate_request": False

    }


@app.get("/status/{project_id}")
def status(

    project_id: str,

    x_api_key: str = Header(default="")

):

    authorize(x_api_key)

    return load_job(project_id)
