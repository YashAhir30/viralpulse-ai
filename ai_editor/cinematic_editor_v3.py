import json
import math
import re
import secrets
import threading
import subprocess
import tempfile

from pathlib import Path
from fastapi import FastAPI, HTTPException, Header


app = FastAPI(title="ViralPulse Cinematic Editor V3")

ROOT = Path.home() / "viralpulse-ai"
MEDIA = ROOT / "media"

PREVIEWS = MEDIA / "previews"
FINAL = MEDIA / "final"

PREVIEWS.mkdir(parents=True, exist_ok=True)
FINAL.mkdir(parents=True, exist_ok=True)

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
        timeout=600
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr[-3000:])

    return result.stdout


def docker_path(path):

    return "/files/" + path.relative_to(
        MEDIA
    ).as_posix()


def local_path(value, allowed_folder):

    if not isinstance(value, str):
        raise ValueError("Invalid media path")

    if not value.startswith("/files/"):
        raise ValueError("Invalid media path")

    path = (MEDIA / value[7:]).resolve()

    allowed = (MEDIA / allowed_folder).resolve()

    if not path.is_relative_to(allowed):
        raise ValueError("Media path not allowed")

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def probe(path):

    output = run([
        FFPROBE,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path)
    ])

    return json.loads(output)


def duration(info):

    value = float(info["format"]["duration"])

    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid media duration")

    return value


def srt_time(seconds):

    milliseconds = round(seconds * 1000)

    h, remainder = divmod(milliseconds, 3600000)
    m, remainder = divmod(remainder, 60000)
    s, ms = divmod(remainder, 1000)

    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def create_subtitles(scenes, durations, path):

    entries = []
    offset = 0

    for index, (scene, length) in enumerate(
        zip(scenes, durations), 1
    ):

        text = str(scene.get("voiceover") or "")
        text = " ".join(text.split())

        if text:

            entries.append(
                f"{index}\n"
                f"{srt_time(offset)} --> "
                f"{srt_time(offset + length)}\n"
                f"{text}"
            )

        offset += length

    if not entries:
        return False

    path.write_text(
        "\n\n".join(entries) + "\n",
        encoding="utf-8"
    )

    return True


def render_project(project_id):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}",
        project_id
    ):
        raise ValueError("Invalid project ID")

    job_path = (
        MEDIA / "motion_jobs" /
        f"{project_id}.json"
    )

    job = json.loads(job_path.read_text())

    if job.get("status") != "PROJECT_GENERATED":
        raise ValueError("Motion project not complete")

    project = job["project"]

    scenes = job["generated_scenes"]

    if len(scenes) != 5:
        raise ValueError("Expected five scenes")

    video_paths = []
    actual_durations = []
    planned_durations = []
    warnings = []

    # Validate actual generated clips.

    for index, scene in enumerate(scenes, 1):

        if scene["scene_number"] != index:
            raise ValueError("Incorrect scene order")

        path = local_path(
            scene["video_path"],
            "ai_videos"
        )

        info = probe(path)

        if not any(
            s.get("codec_type") == "video"
            for s in info.get("streams", [])
        ):
            raise ValueError("Video stream missing")

        actual = duration(info)
        planned = float(scene["duration_seconds"])

        if not math.isfinite(planned):
            raise ValueError("Invalid planned duration")

        if not 3 <= planned <= 8:
            raise ValueError("Invalid scene duration")

        video_paths.append(path)
        actual_durations.append(actual)
        planned_durations.append(planned)

        if abs(actual - planned) > 0.1:

            warnings.append(
                f"Scene {index}: "
                f"planned {planned}s, "
                f"generated {actual}s"
            )

    total_duration = sum(actual_durations)

    motion_matches = all(
        abs(actual - planned) <= 0.1
        for actual, planned in zip(
            actual_durations,
            planned_durations
        )
    )

    # Load completed audio assets if available.

    audio_manifest = (
        MEDIA / "ai_audio" / project_id /
        "audio_manifest.json"
    )

    audio_path = None
    audio_info = {}

    if not motion_matches:

        warnings.append(
            "Motion duration mismatch. "
            "Narration will not be truncated."
        )

    elif audio_manifest.is_file():

        audio_info = json.loads(
            audio_manifest.read_text()
        )

        if (
            audio_info.get("audio_ready") is True
            and audio_info.get("project_id") == project_id
            and audio_info.get("motion_duration_matches")
                is True
        ):

            candidate = local_path(
                audio_info["final_audio_path"],
                f"ai_audio/{project_id}"
            )

            audio_meta = probe(candidate)

            if abs(
                duration(audio_meta) - total_duration
            ) <= 0.1:

                audio_path = candidate

    if audio_path is None:

        warnings.append(
            "No synchronized audio available. "
            "Rendering silent preview."
        )

    benchmark = (
        job.get("generation_profile") == "BENCHMARK"
    )

    production_candidate = (
        not benchmark
        and motion_matches
        and audio_path is not None
    )

    width = 1080 if production_candidate else 540
    height = 1920 if production_candidate else 960

    output_folder = (
        FINAL if production_candidate else PREVIEWS
    )

    suffix = (
        "candidate" if production_candidate else "preview"
    )

    output = output_folder / (
        f"{project_id}_{suffix}.mp4"
    )

    subtitle_path = output_folder / (
        f"{project_id}_{suffix}.srt"
    )

    subtitles_ready = False

    if (
        audio_path is not None
        and project.get("language") != "No Narration"
    ):

        subtitles_ready = create_subtitles(
            scenes,
            actual_durations,
            subtitle_path
        )

    # Assemble clips without repeating scenes
    # or artificially increasing their duration.

    with tempfile.TemporaryDirectory(
        dir=output_folder
    ) as temp:

        temp = Path(temp)

        normalized = []

        for index, path in enumerate(video_paths):

            segment = temp / f"scene_{index:02}.mp4"

            run([
                FFMPEG,
                "-y", "-v", "error",
                "-threads", "2",
                "-i", str(path),
                "-an",
                "-vf",
                f"scale={width}:{height}:"
                "force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:"
                "(ow-iw)/2:(oh-ih)/2,"
                "setsar=1,fps=24",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "21",
                "-pix_fmt", "yuv420p",
                "-threads", "2",
                str(segment)
            ])

            normalized.append(segment)

        concat_file = temp / "clips.txt"

        concat_file.write_text(
            "".join(
                f"file '{p.name}'\n"
                for p in normalized
            )
        )

        joined = temp / "joined.mp4"

        run([
            FFMPEG,
            "-y", "-v", "error",
            "-f", "concat",
            "-safe", "1",
            "-i", str(concat_file),
            "-c", "copy",
            str(joined)
        ])

        rendered = temp / "rendered.mp4"

        command = [
            FFMPEG,
            "-y", "-v", "error",
            "-i", str(joined)
        ]

        if audio_path is not None:

            command += [
                "-i", str(audio_path)
            ]

        if subtitles_ready:

            command += [
                "-i", str(subtitle_path)
            ]

        command += [
            "-map", "0:v:0",
            "-c:v", "copy"
        ]

        if audio_path is not None:

            command += [
                "-map", "1:a:0",
                "-c:a", "aac",
                "-b:a", "128k"
            ]

        else:

            command += ["-an"]

        if subtitles_ready:

            command += [
                "-map", "2:s:0",
                "-c:s", "mov_text"
            ]

        command += [
            "-movflags", "+faststart",
            str(rendered)
        ]

        run(command)

        final_info = probe(rendered)

        final_duration = duration(final_info)

        if abs(
            final_duration - total_duration
        ) > 0.25:

            raise RuntimeError(
                "Unexpected output duration"
            )

        rendered.replace(output)

    result = {

        **job,

        "status": (
            "FINAL_RENDER_CANDIDATE"
            if production_candidate
            else "BENCHMARK_PREVIEW_READY"
        ),

        "editor": "CINEMATIC_V3",

        "render_mode": (
            "PRODUCTION_CANDIDATE"
            if production_candidate
            else "BENCHMARK_PREVIEW"
        ),

        "project_id": project_id,

        "rendered_scenes": len(scenes),

        "duration_seconds": round(
            final_duration, 3
        ),

        "planned_duration_seconds": sum(
            planned_durations
        ),

        "motion_duration_matches": motion_matches,

        "audio_attached": audio_path is not None,

        "subtitles_ready": subtitles_ready,

        "subtitle_path": (
            docker_path(subtitle_path)
            if subtitles_ready else None
        ),

        "output_width": width,

        "output_height": height,

        "fps": 24,

        "video_path": docker_path(output),

        "local_video_path": str(output),

        "file_size_mb": round(
            output.stat().st_size / 1024**2,
            3
        ),

        "warnings": warnings,

        "publishing_status": "BLOCKED"

    }

    manifest = output_folder / (
        f"{project_id}_{suffix}.json"
    )

    manifest.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    return result


@app.get("/health")
def health():

    return {

        "status": "CINEMATIC_EDITOR_READY",

        "version": "3.0",

        "ffmpeg_available":
            Path(FFMPEG).is_file(),

        "ffprobe_available":
            Path(FFPROBE).is_file(),

        "slideshow_fallback": False,

        "publishing_enabled": False

    }


@app.post("/render")
def render(
    request: dict,
    x_api_key: str = Header(default="")
):

    if not secrets.compare_digest(
        x_api_key, API_KEY
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    if not LOCK.acquire(blocking=False):

        raise HTTPException(
            status_code=409,
            detail="Editor busy"
        )

    try:

        return render_project(
            str(request.get("project_id", ""))
        )

    except Exception as error:

        return {

            "project_id": request.get("project_id"),

            "status": "RENDER_FAILED",

            "render_error": str(error),

            "publishing_status": "BLOCKED"

        }

    finally:

        LOCK.release()
