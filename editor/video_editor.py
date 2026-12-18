import subprocess
import json
import re
import math
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps, ImageFont
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="ViralPulse AI Video Editor")

BASE = Path(__file__).resolve().parent.parent
MEDIA = BASE / "media"

WIDTH = 1080
HEIGHT = 1920
FPS = 30

for folder in ["audio", "images", "temp", "output"]:
    (MEDIA / folder).mkdir(parents=True, exist_ok=True)


class RenderRequest(BaseModel):
    project_id: str = Field(pattern=r"^[0-9]+_[0-9]+$")
    video_title: str = "ViralPulse AI"
    audio_path: str
    scenes: list[dict]


def run_command(command):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])

    return result.stdout


def get_duration(file_path):
    output = run_command([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(file_path)
    ])

    return float(json.loads(output)["format"]["duration"])


def find_image(project_id, scene_number):
    for extension in ["jpg", "jpeg", "png", "webp"]:
        image_path = (
            MEDIA / "images" /
            f"{project_id}_scene_{scene_number}.{extension}"
        )

        if image_path.is_file():
            return image_path

    return None


def create_scene_image(
    source_image, output_path, scene_number, total_scenes
):
    colors = [
        (8, 20, 42),
        (20, 12, 45),
        (5, 40, 48),
        (30, 15, 20)
    ]

    base_color = colors[
        (scene_number - 1) % len(colors)
    ]

    canvas = Image.new(
        "RGB", (WIDTH, HEIGHT), base_color
    )

    draw = ImageDraw.Draw(canvas)

    # Create original gradient background
    for y in range(HEIGHT):
        ratio = y / HEIGHT

        color = tuple(
            min(255, int(c + ratio * 45))
            for c in base_color
        )

        draw.line(
            [(0, y), (WIDTH, y)],
            fill=color
        )

    image_used = False

    # Add downloaded image when available
    if source_image:
        try:
            with Image.open(source_image) as img:
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")

                fitted = ImageOps.fit(
                    img, (980, 1200)
                )

                canvas.paste(fitted, (50, 280))
                image_used = True

        except Exception:
            image_used = False

    # Original graphic fallback
    if not image_used:
        draw = ImageDraw.Draw(canvas)

        for i in range(7):
            radius = 120 + i * 65

            draw.ellipse(
                (
                    540 - radius,
                    850 - radius,
                    540 + radius,
                    850 + radius
                ),
                outline=(45, 100, 140),
                width=5
            )

        font = ImageFont.load_default(size=180)

        draw.text(
            (540, 850),
            str(scene_number).zfill(2),
            font=font,
            fill="white",
            anchor="mm"
        )

    # Branding and scene indicator
    draw = ImageDraw.Draw(canvas)

    brand_font = ImageFont.load_default(size=52)
    small_font = ImageFont.load_default(size=34)

    draw.text(
        (540, 140),
        "VIRALPULSE AI",
        font=brand_font,
        fill="white",
        anchor="mm"
    )

    draw.text(
        (540, 1670),
        f"STORY  /  {scene_number:02d}",
        font=small_font,
        fill=(180, 210, 240),
        anchor="mm"
    )

    # Scene progress bar
    draw.rounded_rectangle(
        (100, 1750, 980, 1765),
        radius=7,
        fill=(70, 80, 100)
    )

    progress = int(
        880 * scene_number / total_scenes
    )

    draw.rounded_rectangle(
        (100, 1750, 100 + progress, 1765),
        radius=7,
        fill=(0, 200, 255)
    )

    canvas.save(output_path)

    return image_used


def render_scene(image_path, output_path, frames):
    video_filter = (
        "scale=2160:3840,"
        "zoompan="
        "z='min(zoom+0.0005,1.08)':"
        "x='iw/2-iw/zoom/2':"
        "y='ih/2-ih/zoom/2':"
        f"d={frames}:"
        "s=1080x1920:"
        "fps=30"
    )

    run_command([
        "ffmpeg",
        "-y",
        "-i", str(image_path),
        "-vf", video_filter,
        "-frames:v", str(frames),
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-threads", "2",
        str(output_path)
    ])


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "ViralPulse Video Editor"
    }


@app.post("/render")
def render_video(request: RenderRequest):

    project_id = request.project_id

    expected_audio = (
        f"/files/audio/voiceover_{project_id}.wav"
    )

    if request.audio_path != expected_audio:
        raise HTTPException(
            status_code=400,
            detail="Invalid audio path"
        )

    audio_path = (
        MEDIA / "audio" /
        f"voiceover_{project_id}.wav"
    )

    if not audio_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Voiceover file not found"
        )

    if not 1 <= len(request.scenes) <= 15:
        raise HTTPException(
            status_code=400,
            detail="Invalid number of scenes"
        )

    try:
        audio_duration = get_duration(audio_path)

        if not 1 <= audio_duration <= 120:
            raise ValueError("Invalid audio duration")

        scenes = sorted(
            request.scenes,
            key=lambda s: int(s["scene_number"])
        )

        weights = [
            float(s["duration_seconds"])
            for s in scenes
        ]

        if any(
            not math.isfinite(w) or w <= 0
            for w in weights
        ):
            raise ValueError("Invalid scene durations")

        total_weight = sum(weights)
        total_frames = math.ceil(audio_duration * FPS)

        # Allocate frames according to narration length
        boundaries = [0]
        accumulated = 0

        for weight in weights:
            accumulated += weight

            boundaries.append(
                round(
                    accumulated / total_weight *
                    total_frames
                )
            )

        boundaries[-1] = total_frames

        frame_counts = [
            boundaries[i + 1] - boundaries[i]
            for i in range(len(scenes))
        ]

        if min(frame_counts) < 1:
            raise ValueError("Scene duration too short")

        output_path = (
            MEDIA / "output" /
            f"viral_video_{project_id}.mp4"
        )

        fallback_count = 0

        with tempfile.TemporaryDirectory(
            dir=MEDIA / "temp"
        ) as temp_dir:

            work_dir = Path(temp_dir)
            video_segments = []

            for index, scene in enumerate(scenes):

                scene_number = int(
                    scene["scene_number"]
                )

                source_image = find_image(
                    project_id, scene_number
                )

                scene_image = (
                    work_dir / f"scene_{index}.png"
                )

                scene_video = (
                    work_dir / f"scene_{index}.mp4"
                )

                image_used = create_scene_image(
                    source_image,
                    scene_image,
                    index + 1,
                    len(scenes)
                )

                if not image_used:
                    fallback_count += 1

                render_scene(
                    scene_image,
                    scene_video,
                    frame_counts[index]
                )

                video_segments.append(scene_video)

            # Create FFmpeg concatenation list
            concat_file = work_dir / "concat.txt"

            concat_file.write_text(
                "\n".join(
                    f"file '{path.name}'"
                    for path in video_segments
                ),
                encoding="utf-8"
            )

            # Combine all scenes and attach voiceover
            run_command([
                "ffmpeg",
                "-y",
                "-f", "concat",
                "-safe", "1",
                "-i", str(concat_file),
                "-i", str(audio_path),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                str(output_path)
            ])

        return {
            "status": "VIDEO_READY",
            "project_id": project_id,
            "video_title": request.video_title,
            "video_path": (
                f"/files/output/"
                f"viral_video_{project_id}.mp4"
            ),
            "duration_seconds": round(
                audio_duration, 2
            ),
            "resolution": "1080x1920",
            "fps": FPS,
            "total_scenes": len(scenes),
            "fallback_scenes": fallback_count
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
