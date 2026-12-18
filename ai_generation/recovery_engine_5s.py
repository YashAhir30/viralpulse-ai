import json
import time
import re
import sys
import fcntl
import argparse
import hashlib
import subprocess

from pathlib import Path

from production_motion import (
    generate_motion_video,
    request_json
)

ROOT = Path.home() / "viralpulse-ai"
MEDIA = ROOT / "media"
RECOVERY = MEDIA / "recovery"

RECOVERY.mkdir(parents=True, exist_ok=True)

FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"
FFPROBE = "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe"

GUARD = ROOT / "ai_generation/resource_guard.py"

MAX_ATTEMPTS = 2


def save(path, data):

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )

    temp.replace(path)


def check_resources():

    health = subprocess.check_output([
        "curl", "-fsS", "--max-time", "10",
        "http://127.0.0.1:8005/health"
    ], text=True)

    if json.loads(health).get("active_project"):
        raise RuntimeError("Motion API project active")

    queue = request_json("/queue")

    if queue.get("queue_running") or queue.get("queue_pending"):
        raise RuntimeError("ComfyUI is busy")

    request_json("/system_stats")

    subprocess.run([
        "curl", "-fsS", "--max-time", "10",
        "-X", "POST",
        "http://127.0.0.1:8188/free",
        "-H", "Content-Type: application/json",
        "-d", '{"unload_models":true,"free_memory":true}'
    ], check=True, capture_output=True)

    time.sleep(30)

    result = subprocess.run([
        sys.executable, str(GUARD)
    ], capture_output=True, text=True, timeout=30)

    if result.returncode != 0:
        raise RuntimeError("Resource Guard failed")

    report = json.loads(result.stdout)

    print(json.dumps(report, indent=2), flush=True)

    if report.get("generation_allowed") is not True:
        raise RuntimeError("RESOURCE_PAUSED")

    queue = request_json("/queue")

    if queue.get("queue_running") or queue.get("queue_pending"):
        raise RuntimeError("ComfyUI became busy")


def inspect_clip(result, expected_duration):

    value = result["video_path"]

    if not value.startswith("/files/ai_videos/"):
        raise ValueError("Invalid video path")

    path = (MEDIA / value[7:]).resolve()

    if not path.is_relative_to(
        (MEDIA / "ai_videos").resolve()
    ):
        raise ValueError("Invalid media location")

    if not path.is_file():
        raise FileNotFoundError(path)

    actual_duration = float(
        subprocess.check_output([
            FFPROBE,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1",
            str(path)
        ], text=True).strip()
    )

    process = subprocess.run([
        FFMPEG,
        "-hide_banner",
        "-nostdin",
        "-xerror",
        "-threads", "2",
        "-filter_threads", "1",
        "-i", str(path),
        "-map", "0:v:0",
        "-vf",
        "scale=144:256,"
        "blackdetect=d=0.3:pix_th=0.10,"
        "freezedetect=n=0.003:d=0.75",
        "-an",
        "-f", "null",
        "-"
    ], capture_output=True, text=True, timeout=120)

    issues = []

    if process.returncode != 0:
        issues.append("Decode failure")

    if abs(actual_duration - expected_duration) > 0.1:
        issues.append("Duration mismatch")

    if "black_start:" in process.stderr:
        issues.append("Black interval detected")

    if "freeze_start:" in process.stderr:
        issues.append("Frozen interval detected")

    return {
        "actual_duration_seconds": actual_duration,
        "passed": not issues,
        "issues": issues
    }


def generate_scene(scene, duration, record, state_path, state):

    if record.get("status") == "SCENE_APPROVED":
        print("Reusing approved scene", flush=True)
        return record["result"]

    if record.get("status") == "ATTEMPT_IN_PROGRESS":
        raise RuntimeError(
            "Previous attempt interrupted; "
            "inspect ComfyUI queue before recovery"
        )

    attempts = record.setdefault("attempts", [])

    while len(attempts) < MAX_ATTEMPTS:

        check_resources()

        attempt = len(attempts) + 1

        seed = (
            int(scene["seed"]) + (attempt - 1) * 1009
        ) % (2**32)

        entry = {
            "attempt": attempt,
            "seed": seed
        }

        attempts.append(entry)

        record["status"] = "ATTEMPT_IN_PROGRESS"

        save(state_path, state)

        try:

            result = generate_motion_video(
                image_prompt=scene["image_prompt"],
                motion_prompt=scene["motion_prompt"],
                negative_prompt=scene.get(
                    "negative_prompt", ""
                ),
                seed=seed,
                duration_seconds=duration
            )

            entry["result"] = result

            quality = inspect_clip(result, duration)

            entry["quality"] = quality

        except Exception as error:

            entry["error"] = str(error)

            record["status"] = "REVIEW_REQUIRED"

            save(state_path, state)

            # Do not automatically retry an uncertain
            # generation request or transport failure.

            raise

        if quality["passed"]:

            record["status"] = "SCENE_APPROVED"

            record["result"] = result

            save(state_path, state)

            return result

        record["status"] = "QUALITY_REJECTED"

        save(state_path, state)

        print(quality["issues"], flush=True)

    raise RuntimeError("Maximum attempts reached")


def execute(project_id, pilot):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,80}", project_id
    ):
        raise ValueError("Invalid project ID")

    original = json.loads((
        MEDIA / "motion_jobs" /
        f"{project_id}.json"
    ).read_text())

    if original["status"] != "PROJECT_GENERATED":
        raise ValueError("Original project incomplete")

    scenes = original["project"]["scenes"]

    if len(scenes) != 5:
        raise ValueError("Expected five scenes")

    new_id = project_id + "_RECOVERY"

    state_path = RECOVERY / (
        f"{project_id}_pilot_5s.json" if pilot
        else f"{new_id}.json"
    )

    if not pilot:

        pilot_path = RECOVERY / f"{project_id}_pilot_5s.json"

        if not pilot_path.is_file():
            raise RuntimeError("Complete pilot test first")

        pilot_state = json.loads(pilot_path.read_text())

        if pilot_state.get("status") != "PILOT_PASSED":
            raise RuntimeError("Pilot has not passed")

    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"scenes": {}}
    )

    state["status"] = "RECOVERY_IN_PROGRESS"

    save(state_path, state)

    generated = []

    try:

        for scene in scenes[:1] if pilot else scenes:

            number = str(scene["scene_number"])

            duration = (
                5 if pilot else float(
                    scene["duration_seconds"]
                )
            )

            if duration != int(duration):
                raise ValueError("Expected integer duration")

            record = state["scenes"].setdefault(
                number, {"attempts": []}
            )

            if record.get("status") == "REVIEW_REQUIRED":
                raise RuntimeError(
                    "Previous uncertain failure requires review"
                )

            result = generate_scene(
                scene,
                int(duration),
                record,
                state_path,
                state
            )

            generated.append({

                **scene,

                "project_id": new_id,

                "video_path": result["video_path"],

                "generated_duration_seconds":
                    result["duration_seconds"],

                "generated_frames":
                    result["generated_frames"],

                "generation_seconds":
                    result["generation_seconds"],

                "actual_seed": result["seed"],

                "status": "SCENE_GENERATED"

            })

        if pilot:

            state["status"] = "PILOT_PASSED"

        else:

            project = dict(original["project"])

            project["project_id"] = new_id

            project["generation_profile"] = "BENCHMARK"

            project["scenes"] = [
                {**s, "project_id": new_id}
                for s in scenes
            ]

            fingerprint = hashlib.sha256(
                json.dumps(
                    project,
                    sort_keys=True,
                    ensure_ascii=False
                ).encode()
            ).hexdigest()

            job = {

                "project_id": new_id,

                "project": project,

                "fingerprint": fingerprint,

                "source_project_id": project_id,

                "status": "PROJECT_GENERATED",

                "generation_profile": "BENCHMARK",

                "total_scenes": 5,

                "completed_scenes": 5,

                "current_scene": 5,

                "progress": 100,

                "generated_scenes": generated,

                "updated_at": time.time(),

                "publishing_status": "BLOCKED"

            }

            target = (
                MEDIA / "motion_jobs" /
                f"{new_id}.json"
            )

            if not target.exists():
                save(target, job)

            state["status"] = "RECOVERY_COMPLETED"

            state["recovered_project_id"] = new_id

    except Exception as error:

        state["status"] = "RECOVERY_PAUSED"

        state["error"] = str(error)

        save(state_path, state)

        raise

    finally:

        queue = request_json("/queue")

        if not queue.get("queue_running") and not queue.get("queue_pending"):

            subprocess.run([
                "curl", "-fsS",
                "--max-time", "10",
                "-X", "POST",
                "http://127.0.0.1:8188/free",
                "-H", "Content-Type: application/json",
                "-d", '{"unload_models":true,"free_memory":true}'
            ], capture_output=True)

    state.pop("error", None)

    save(state_path, state)

    print(json.dumps(state, indent=2))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("project_id")

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    with (RECOVERY / ".recovery.lock").open("a") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        execute(args.project_id, args.pilot)
