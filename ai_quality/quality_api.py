import json
import math
import re
import secrets
import hashlib
import threading
import subprocess

from pathlib import Path
from fastapi import FastAPI, Header, HTTPException


app = FastAPI(title="ViralPulse AI Quality Control")

ROOT = Path.home() / "viralpulse-ai"

MEDIA = ROOT / "media"

REPORTS = MEDIA / "quality_reports"

REPORTS.mkdir(parents=True, exist_ok=True)

FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"

FFPROBE = "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe"

API_KEY = (
    ROOT / "ai_generation/motion_api.key"
).read_text().strip()

LOCK = threading.Lock()


def run(command):

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:

        raise RuntimeError(result.stderr[-2000:])

    return result


def local_path(value, folder):

    if not isinstance(value, str):

        raise ValueError("Invalid media path")

    if not value.startswith("/files/"):

        raise ValueError("Invalid media path")

    path = (MEDIA / value[7:]).resolve()

    allowed = (MEDIA / folder).resolve()

    if not path.is_relative_to(allowed):

        raise ValueError("Media path not allowed")

    if not path.is_file():

        raise FileNotFoundError(path)

    return path


def probe(path):

    result = run([
        FFPROBE,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path)
    ])

    return json.loads(result.stdout)


def get_duration(info):

    value = float(info["format"]["duration"])

    if not math.isfinite(value) or value <= 0:

        raise ValueError("Invalid media duration")

    return value


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as source:

        for chunk in iter(
            lambda: source.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def inspect_motion(path):

    result = run([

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

    ])

    logs = result.stderr

    black = len(
        re.findall(r"black_start:", logs)
    )

    frozen = len(
        re.findall(r"freeze_start:", logs)
    )

    return {

        "black_intervals": black,

        "freeze_intervals": frozen,

        "motion_check_passed":
            black == 0 and frozen == 0

    }


def inspect_audio(path):

    result = run([

        FFMPEG,

        "-hide_banner",

        "-nostdin",

        "-xerror",

        "-threads", "2",

        "-i", str(path),

        "-map", "0:a:0",

        "-vn",

        "-af", "volumedetect",

        "-f", "null",

        "-"

    ])

    logs = result.stderr

    def read_level(name):

        match = re.search(
            rf"{name}:\s*(-?(?:inf|\d+(?:\.\d+)?))",
            logs
        )

        if not match:

            return None

        value = float(match.group(1))

        return value if math.isfinite(value) else -120

    return {

        "mean_volume_db":
            read_level("mean_volume"),

        "peak_volume_db":
            read_level("max_volume")

    }


def check_quality(project_id, render_status):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}",
        project_id
    ):

        raise ValueError("Invalid project ID")

    if render_status == "BENCHMARK_PREVIEW_READY":

        folder = "previews"

        suffix = "preview"

    elif render_status == "FINAL_RENDER_CANDIDATE":

        folder = "final"

        suffix = "candidate"

    else:

        return {

            "project_id": project_id,

            "status": "QUALITY_CHECK_SKIPPED",

            "reason": "Rendering not successful",

            "publishing_status": "BLOCKED"

        }

    manifest_path = (
        MEDIA / folder /
        f"{project_id}_{suffix}.json"
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    if (
        manifest.get("project_id") != project_id
        or manifest.get("status") != render_status
    ):

        raise ValueError("Render manifest mismatch")

    video = local_path(
        manifest["video_path"],
        folder
    )

    expected = (
        MEDIA / folder /
        f"{project_id}_{suffix}.mp4"
    ).resolve()

    if video != expected:

        raise ValueError("Unexpected rendered file")

    info = probe(video)

    streams = info.get("streams", [])

    video_stream = next(
        (s for s in streams
         if s.get("codec_type") == "video"),
        None
    )

    if video_stream is None:

        raise ValueError("Video stream missing")

    audio_stream = next(
        (s for s in streams
         if s.get("codec_type") == "audio"),
        None
    )

    width = int(video_stream["width"])

    height = int(video_stream["height"])

    duration = get_duration(info)

    language = manifest["project"].get("language")

    issues = []

    warnings = []

    scene_reports = []

    hashes = set()

    actual_total = 0.0

    planned_total = 0.0

    scenes = manifest.get("generated_scenes", [])

    if len(scenes) != 5:

        raise ValueError("Expected exactly five scenes")

    # CHECK 1: Scene quality and motion.

    for index, scene in enumerate(scenes, 1):

        if scene.get("scene_number") != index:

            raise ValueError("Incorrect scene order")

        source = local_path(
            scene["video_path"],
            "ai_videos"
        )

        source_info = probe(source)

        actual = get_duration(source_info)

        planned = float(
            scene["duration_seconds"]
        )

        if (
            not math.isfinite(planned)
            or not 3 <= planned <= 8
        ):

            raise ValueError("Invalid planned duration")

        actual_total += actual

        planned_total += planned

        motion = inspect_motion(source)

        digest = file_hash(source)

        duplicate = digest in hashes

        hashes.add(digest)

        duration_matches = (
            abs(actual - planned) <= 0.1
        )

        if duplicate:

            issues.append(
                f"Duplicate scene file: {index}"
            )

        if not duration_matches:

            issues.append(
                f"Scene {index} duration mismatch"
            )

        if motion["black_intervals"] > 0:

            issues.append(
                f"Black interval in scene {index}"
            )

        if motion["freeze_intervals"] > 0:

            issues.append(
                f"Frozen interval in scene {index}"
            )

        scene_reports.append({

            "scene_number": index,

            "actual_duration_seconds": actual,

            "planned_duration_seconds": planned,

            "duration_matches": duration_matches,

            "duplicate_file": duplicate,

            "sha256": digest,

            **motion

        })

    # CHECK 2: Final video integrity.

    final_motion = inspect_motion(video)

    if not final_motion["motion_check_passed"]:

        issues.append(
            "Rendered video has black or frozen intervals"
        )

    if width * 16 != height * 9:

        issues.append("Incorrect aspect ratio")

    if width < 1080 or height < 1920:

        issues.append("Below production resolution")

    if not 15 <= duration <= 40.25:

        issues.append(
            "Outside production duration range"
        )

    if abs(duration - actual_total) > 0.25:

        issues.append(
            "Rendered duration differs from source clips"
        )

    if abs(duration - planned_total) > 0.25:

        issues.append(
            "Rendered duration differs from story"
        )

    if manifest.get("motion_duration_matches") is not True:

        issues.append(
            "Motion timeline not approved"
        )

    # CHECK 3: Audio quality.

    audio_report = {}

    if audio_stream is None:

        issues.append(
            "Synchronized audio track missing"
        )

    else:

        audio_report = inspect_audio(video)

        audio_duration = audio_stream.get("duration")

        video_duration = video_stream.get("duration")

        if (
            audio_duration not in (None, "N/A")
            and video_duration not in (None, "N/A")
        ):

            audio_duration = float(audio_duration)

            video_duration = float(video_duration)

            if abs(
                audio_duration - video_duration
            ) > 0.25:

                issues.append(
                    "Audio/video duration mismatch"
                )

        else:

            issues.append(
                "Audio/video sync could not be verified"
            )

        mean = audio_report["mean_volume_db"]

        peak = audio_report["peak_volume_db"]

        if mean is None or peak is None:

            issues.append(
                "Audio volume analysis unavailable"
            )

        elif language != "No Narration" and mean < -45:

            issues.append(
                "Narrated audio too quiet"
            )

        if peak is not None and peak >= -0.1:

            warnings.append(
                "Audio peak near digital maximum"
            )

    # CHECK 4: Publishing eligibility.

    if manifest.get("generation_profile") == "BENCHMARK":

        issues.append(
            "Benchmark content is not publishable"
        )

    if render_status != "FINAL_RENDER_CANDIDATE":

        issues.append(
            "Production render required"
        )

    technical_passed = len(issues) == 0

    result = {

        "project_id": project_id,

        "status": (
            "TECHNICAL_QUALITY_PASSED"
            if technical_passed
            else "QUALITY_REJECTED"
        ),

        "technical_quality_passed":
            technical_passed,

        "semantic_quality_verified": False,

        "video_path": manifest["video_path"],

        "video_sha256": file_hash(video),

        "duration_seconds": round(duration, 3),

        "planned_duration_seconds": planned_total,

        "output_width": width,

        "output_height": height,

        "language": language,

        "audio_available":
            audio_stream is not None,

        "audio_report": audio_report,

        "final_motion_report": final_motion,

        "scene_reports": scene_reports,

        "total_issues": len(issues),

        "quality_issues": issues,

        "quality_warnings": warnings,

        "regeneration_required":
            not technical_passed,

        "publishing_eligible": False,

        "publishing_status": "BLOCKED"

    }

    report_path = REPORTS / (
        f"{project_id}_{suffix}_quality.json"
    )

    report_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return result


@app.get("/health")
def health():

    return {

        "status": "QUALITY_API_READY",

        "ffmpeg_available":
            Path(FFMPEG).is_file(),

        "ffprobe_available":
            Path(FFPROBE).is_file(),

        "quality_engine": "TECHNICAL_VALIDATION",

        "additional_ai_models": False,

        "publishing_enabled": False

    }


@app.post("/check")
def check(
    request: dict,
    x_api_key: str = Header(default="")
):

    if not secrets.compare_digest(
        x_api_key,
        API_KEY
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    if not LOCK.acquire(blocking=False):

        raise HTTPException(
            status_code=409,
            detail="Quality checker busy"
        )

    try:

        return check_quality(

            str(request.get("project_id", "")),

            str(request.get("render_status", ""))

        )

    except Exception as error:

        return {

            "project_id":
                request.get("project_id"),

            "status": "QUALITY_CHECK_FAILED",

            "technical_quality_passed": False,

            "quality_error": str(error),

            "publishing_eligible": False,

            "publishing_status": "BLOCKED"

        }

    finally:

        LOCK.release()
