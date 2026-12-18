import json
import re
import sys
from pathlib import Path

from mlx_visual_quality import check_video

ROOT = Path.home() / "viralpulse-ai"
MEDIA = ROOT / "media"

SOURCE = MEDIA / "mlx_jobs"
DESTINATION = MEDIA / "motion_jobs"


def export_project(project_id):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", project_id
    ):
        raise RuntimeError("INVALID_PROJECT_ID")

    source_file = SOURCE / (project_id + ".json")

    if not source_file.is_file():
        raise RuntimeError("PROJECT_NOT_FOUND")

    job = json.loads(source_file.read_text())

    if job.get("status") != "PROJECT_GENERATED":
        raise RuntimeError("PROJECT_NOT_COMPLETE")

    if job.get("pilot"):
        raise RuntimeError("PILOT_NOT_SUPPORTED")

    scenes = job.get("generated_scenes", [])

    if len(scenes) != 5:
        raise RuntimeError("EXPECTED_FIVE_SCENES")

    folder = (SOURCE / project_id).resolve()

    total_duration = 0

    for number, scene in enumerate(scenes, 1):

        if scene.get("scene_number") != number:
            raise RuntimeError("INVALID_SCENE_ORDER")

        video = Path(
            scene["local_video_path"]
        ).resolve()

        if not video.is_relative_to(folder):
            raise RuntimeError("INVALID_VIDEO_PATH")

        if not video.is_file():
            raise RuntimeError("VIDEO_NOT_FOUND")

        quality = check_video(video)

        if (
            not quality.get("basic_visual_passed")
            or quality.get("frames") != 49
            or abs(quality.get("fps", 0) - 16) > 0.1
        ):
            raise RuntimeError(
                f"SCENE_{number}_QUALITY_FAILED"
            )

        scene["quality"] = quality

        scene["actual_seed"] = scene["seed"]

        scene["video_path"] = (
            "/files/" +
            video.relative_to(MEDIA).as_posix()
        )

        scene["generated_duration_seconds"] = (
            quality["duration_seconds"]
        )

        scene["generated_frames"] = quality["frames"]

        scene["status"] = "SCENE_GENERATED"

        total_duration += (
            quality["frames"] / quality["fps"]
        )

        print(
            f"SCENE_{number}_REVALIDATED:",
            video.name,
            flush=True
        )

    job["generation_profile"] = "BENCHMARK"
    job["provider"] = "FastMetal-1.3B-QAD"

    job["publishing_status"] = "BLOCKED"
    job["publishing_eligible"] = False
    job["semantic_quality_verified"] = False

    job["bridge_version"] = "1.0"

    job["total_generated_duration_seconds"] = round(
        total_duration, 2
    )

    DESTINATION.mkdir(
        parents=True,
        exist_ok=True
    )

    target = DESTINATION / (
        project_id + ".json"
    )

    if target.exists():

        existing = json.loads(
            target.read_text()
        )

        if existing != job:
            raise RuntimeError(
                "DESTINATION_ALREADY_EXISTS"
            )

        print("PROJECT_ALREADY_EXPORTED")

    else:

        with target.open("x") as file:

            json.dump(job, file, indent=2)

    print("EXPORTED_PROJECT:", target)

    print(
        "TOTAL_DURATION:",
        round(total_duration, 2)
    )

    print("PUBLISHING_BLOCKED")

    print("MLX_PRODUCTION_BRIDGE_PASSED")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit("PROJECT_ID_REQUIRED")

    export_project(sys.argv[1])
