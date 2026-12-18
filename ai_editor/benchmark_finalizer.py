import json
import sys
import re
import hashlib
import subprocess

from pathlib import Path

ROOT = Path.home() / "viralpulse-ai"
MEDIA = ROOT / "media"

FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"
FFPROBE = "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe"

POLICY_ISSUES = {
    "Below production resolution",
    "Benchmark content is not publishable",
    "Production render required"
}


def finalize(project_id):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", project_id
    ):
        raise RuntimeError("INVALID_PROJECT_ID")

    preview = MEDIA / "previews"

    source = preview / (
        project_id + "_preview.mp4"
    )

    report_path = MEDIA / "quality_reports" / (
        project_id + "_preview_quality.json"
    )

    output = preview / (
        project_id + "_captioned.mp4"
    )

    if not source.is_file():
        raise RuntimeError("PREVIEW_NOT_FOUND")

    if not report_path.is_file():
        raise RuntimeError("QUALITY_REPORT_NOT_FOUND")

    report = json.loads(report_path.read_text())

    with source.open("rb") as file:
        checksum = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    if checksum != report.get("video_sha256"):
        raise RuntimeError("QUALITY_REPORT_HASH_MISMATCH")

    issues = set(report.get("quality_issues", []))

    actual_defects = issues - POLICY_ISSUES

    if actual_defects:
        raise RuntimeError(
            "TECHNICAL_DEFECTS: " + str(actual_defects)
        )

    if not report.get("final_motion_report", {}).get(
        "motion_check_passed"
    ):
        raise RuntimeError("MOTION_CHECK_FAILED")

    if not report.get("audio_available"):
        raise RuntimeError("AUDIO_MISSING")

    scenes = report.get("scene_reports", [])

    if len(scenes) != 5:
        raise RuntimeError("EXPECTED_FIVE_SCENES")

    for scene in scenes:
        if (
            not scene.get("motion_check_passed")
            or not scene.get("duration_matches")
            or scene.get("duplicate_file")
        ):
            raise RuntimeError("SCENE_CHECK_FAILED")

    print("BENCHMARK_CHECK_PASSED", flush=True)
    print("SCENE_REGENERATION_NOT_REQUIRED", flush=True)

    def probe(path):

        return json.loads(
            subprocess.check_output([
                FFPROBE,
                "-v", "error",
                "-show_streams",
                "-show_format",
                "-of", "json",
                str(path)
            ], text=True)
        )

    original = probe(source)

    if not any(
        s["codec_type"] == "subtitle"
        for s in original["streams"]
    ):
        raise RuntimeError("SUBTITLE_STREAM_MISSING")

    style = (
        "FontName=Devanagari Sangam MN,"
        "FontSize=14,"
        "PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,"
        "Bold=-1,"
        "BorderStyle=1,"
        "Outline=2,"
        "Shadow=1,"
        "Alignment=2,"
        "MarginL=15,"
        "MarginR=15,"
        "MarginV=40"
    )

    video_filter = (
        f"subtitles={source.name}:"
        f"si=0:force_style='{style}'"
    )

    if output.exists():
        raise RuntimeError(
            "CAPTIONED_OUTPUT_ALREADY_EXISTS"
        )

    temporary = output.with_name(
        output.stem + "_temp.mp4"
    )

    subprocess.run([
        FFMPEG,
        "-hide_banner",
        "-n",
        "-i", source.name,
        "-vf", video_filter,
        "-map", "0:v:0",
        "-map", "0:a:0",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "19",
        "-threads", "2",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(temporary)
    ], cwd=preview, check=True)

    rendered = probe(temporary)

    video = next(
        s for s in rendered["streams"]
        if s["codec_type"] == "video"
    )

    if not any(
        s["codec_type"] == "audio"
        for s in rendered["streams"]
    ):
        raise RuntimeError("OUTPUT_AUDIO_MISSING")

    duration = float(
        rendered["format"]["duration"]
    )

    original_duration = float(
        original["format"]["duration"]
    )

    if abs(duration - original_duration) > 0.15:
        raise RuntimeError("OUTPUT_TIMING_MISMATCH")

    subprocess.run([
        FFMPEG, "-v", "error", "-xerror",
        "-i", str(temporary),
        "-f", "null", "-"
    ], check=True)

    temporary.rename(output)

    result = {
        "project_id": project_id,
        "status": "CAPTIONED_BENCHMARK_READY",
        "video_path": str(output),
        "width": video["width"],
        "height": video["height"],
        "duration_seconds": duration,
        "scene_regeneration_required": False,
        "subtitle_visual_verification": False,
        "semantic_quality_verified": False,
        "publishing_eligible": False,
        "publishing_status": "BLOCKED"
    }

    output.with_suffix(".json").write_text(
        json.dumps(result, indent=2)
    )

    print(json.dumps(result, indent=2))

    print("BENCHMARK_FINALIZER_PASSED")

    subprocess.run(["open", str(output)])


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit("PROJECT_ID_REQUIRED")

    finalize(sys.argv[1])
