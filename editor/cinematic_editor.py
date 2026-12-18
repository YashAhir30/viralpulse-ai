from pathlib import Path
from threading import Lock
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from PIL import Image, ImageOps, ImageDraw, ImageFilter

import subprocess
import tempfile
import math
import re


app = FastAPI(
    title="ViralPulse Cinematic Renderer V2"
)

ROOT = Path.home() / "viralpulse-ai"
MEDIA = ROOT / "media"

OUTPUT = MEDIA / "output"
TEMP = MEDIA / "temp"
FONTS = MEDIA / "fonts"

FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"
FFPROBE = "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe"

WIDTH = 1080
HEIGHT = 1920
FPS = 30

render_lock = Lock()

for folder in [OUTPUT, TEMP, FONTS]:
    folder.mkdir(parents=True, exist_ok=True)


class Scene(BaseModel):

    scene_number: int

    duration_seconds: float = Field(gt=0, le=60)

    voiceover: str = ""

    caption: str = ""

    search_keyword: str = ""

    image_path: Optional[str] = None

    visual_type: str = "motion_graphics"

    visual_description: str = ""

    fallback_graphic_type: str = "infographic"

    fallback_graphic_description: str = ""

    camera_movement: str = "zoom_in"

    transition: str = "fade"

    sound_effect: str = "none"


class RenderRequest(BaseModel):

    project_id: str

    video_title: str = "ViralPulse AI"

    audio_path: str

    visual_theme: str = "documentary"

    music_path: Optional[str] = None

    scenes: list[Scene]


def run(command, cwd=None):

    result = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr[-2500:]
        )

    return result.stdout


def resolve_media(path, folder):

    if not path:
        raise ValueError("Missing media path")

    if path.startswith("/files/"):
        path = path[7:]

    target = (MEDIA / path).resolve()

    allowed = (MEDIA / folder).resolve()

    if not target.is_relative_to(allowed):
        raise ValueError("Invalid media path")

    if not target.is_file():
        raise FileNotFoundError(str(target))

    return target


def audio_duration(path):

    result = run([
        FFPROBE,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ])

    duration = float(result.strip())

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid audio duration")

    return duration


def make_background(scene, output_path):

    image_used = False

    if scene.image_path:

        try:

            path = resolve_media(
                scene.image_path,
                "images"
            )

            with Image.open(path) as original:

                image = ImageOps.exif_transpose(
                    original
                ).convert("RGB")

                # Blurred background preserves portrait
                # layout without stretching the image.

                background = ImageOps.fit(
                    image,
                    (WIDTH, HEIGHT)
                ).filter(
                    ImageFilter.GaussianBlur(45)
                )

                background = Image.blend(
                    background,
                    Image.new(
                        "RGB",
                        background.size,
                        (5, 12, 25)
                    ),
                    0.45
                )

                foreground = ImageOps.contain(
                    image,
                    (1000, 1350),
                    Image.Resampling.LANCZOS
                )

                x = (WIDTH - foreground.width) // 2
                y = (HEIGHT - foreground.height) // 2 - 70

                background.paste(
                    foreground,
                    (x, y)
                )

                image_used = True

        except Exception:

            image_used = False

    if not image_used:

        # Original editorial graphic background.

        background = Image.new(
            "RGB",
            (WIDTH, HEIGHT)
        )

        draw = ImageDraw.Draw(background)

        for y in range(HEIGHT):

            ratio = y / HEIGHT

            color = (
                int(8 + ratio * 12),
                int(18 + ratio * 20),
                int(35 + ratio * 35)
            )

            draw.line(
                [(0, y), (WIDTH, y)],
                fill=color
            )

        # Decorative technical grid

        for x in range(0, WIDTH, 100):

            draw.line(
                [(x, 0), (x, HEIGHT)],
                fill=(20, 36, 58),
                width=1
            )

        for y in range(0, HEIGHT, 100):

            draw.line(
                [(0, y), (WIDTH, y)],
                fill=(20, 36, 58),
                width=1
            )

        # Accent blocks

        draw.rounded_rectangle(
            (80, 520, 1000, 1210),
            radius=35,
            fill=(14, 29, 48),
            outline=(56, 110, 155),
            width=3
        )

        draw.rounded_rectangle(
            (100, 550, 280, 565),
            radius=7,
            fill=(255, 208, 55)
        )

    background.save(
        output_path,
        quality=95
    )

    return image_used


def clean_text(text):

    return (
        str(text or "")
        .replace("\\", " ")
        .replace("{", "")
        .replace("}", "")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


def wrap_text(text, max_chars=23):

    words = clean_text(text).split()

    lines = []
    current = ""

    for word in words:

        proposed = (
            current + " " + word
        ).strip()

        if len(proposed) > max_chars and current:

            lines.append(current)
            current = word

        else:

            current = proposed

    if current:
        lines.append(current)

    return r"\N".join(lines)


def ass_time(seconds):

    cs = max(0, round(seconds * 100))

    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)

    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def make_scene_overlay(
    scene,
    duration,
    image_used,
    total_scenes,
    output_path
):

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Brand,Arial,43,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,3,12,0,8,50,50,85,1
Style: Headline,Noto Sans Devanagari,82,&H0037D0FF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,2,5,115,115,0,1
Style: Label,Arial,29,&H00DDDDDD,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,8,50,50,240,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    end = ass_time(duration)

    caption = wrap_text(
        scene.caption or "एक नई जानकारी"
    )

    lines = [header]

    lines.append(
        f"Dialogue: 0,0:00:00.00,{end},"
        "Brand,,0,0,0,,"
        "VIRALPULSE AI\n"
    )

    if image_used:

        # Clearly identify image as illustrative.

        lines.append(
            f"Dialogue: 0,0:00:00.00,{end},"
            "Label,,0,0,0,,"
            "ILLUSTRATIVE VISUAL\n"
        )

    else:

        # Editorial headline instead of meaningless
        # numbered-circle placeholders.

        lines.append(
            f"Dialogue: 0,0:00:00.00,{end},"
            "Headline,,0,0,0,,"
            + r"{\pos(540,850)\fad(180,180)}"
            + caption + "\n"
        )

    output_path.write_text(
        "".join(lines),
        encoding="utf-8"
    )


def movement_filter(movement, frames):

    denominator = max(frames - 1, 1)

    center_x = "iw/2-iw/zoom/2"
    center_y = "ih/2-ih/zoom/2"

    zoom = f"1+0.10*on/{denominator}"
    x = center_x
    y = center_y

    if movement == "zoom_out":

        zoom = f"1.10-0.10*on/{denominator}"

    elif movement == "pan_left":

        zoom = "1.10"
        x = f"(iw-iw/zoom)*(1-on/{denominator})"

    elif movement == "pan_right":

        zoom = "1.10"
        x = f"(iw-iw/zoom)*on/{denominator}"

    elif movement == "static":

        zoom = "1"

    return (
        "scale=2160:3840,"
        f"zoompan=z='{zoom}':"
        f"x='{x}':y='{y}':"
        f"d={frames}:"
        f"s={WIDTH}x{HEIGHT}:fps={FPS}"
    )


def render_scene(
    scene,
    frames,
    folder,
    total_scenes
):

    duration = frames / FPS

    number = scene.scene_number

    background = folder / f"background_{number}.jpg"

    overlay = folder / f"overlay_{number}.ass"

    output = folder / f"scene_{number}.mp4"

    image_used = make_background(
        scene,
        background
    )

    make_scene_overlay(
        scene,
        duration,
        image_used,
        total_scenes,
        overlay
    )

    movement = (
        scene.camera_movement
        if image_used
        else "static"
    )

    filters = movement_filter(
        movement,
        frames
    )

    filters += (
        f",ass={overlay.name}:"
        "fontsdir=fonts"
    )

    if scene.transition == "fade" and duration > 0.6:

        filters += (
            ",fade=t=in:st=0:d=0.12,"
            f"fade=t=out:st={duration - 0.12}:d=0.12"
        )

    filters += ",format=yuv420p"

    run([

        FFMPEG,

        "-y",

        "-i", background.name,

        "-vf", filters,

        "-frames:v", str(frames),

        "-an",

        "-c:v", "libx264",

        "-preset", "veryfast",

        "-crf", "20",

        "-pix_fmt", "yuv420p",

        output.name

    ], cwd=str(folder))

    return output, image_used


@app.get("/health")
def health():

    return {

        "status": "CINEMATIC_RENDERER_V2_READY",

        "ffmpeg_available":
            Path(FFMPEG).is_file(),

        "ffprobe_available":
            Path(FFPROBE).is_file(),

        "font_available":
            (FONTS / "NotoSansDevanagari.ttf").is_file(),

        "resolution": "1080x1920",

        "fps": FPS
    }


@app.post("/render")
def render(request: RenderRequest):

    try:

        if not re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}",
            request.project_id
        ):
            raise ValueError("Invalid project ID")

        scenes = sorted(
            request.scenes,
            key=lambda s: s.scene_number
        )

        if not 1 <= len(scenes) <= 10:
            raise ValueError("Invalid scene count")

        if [
            s.scene_number for s in scenes
        ] != list(range(1, len(scenes) + 1)):

            raise ValueError(
                "Duplicate or missing scene numbers"
            )

        audio = resolve_media(
            request.audio_path,
            "audio"
        )

        duration = audio_duration(audio)

        if duration > 180:
            raise ValueError(
                "Audio exceeds supported duration"
            )

        total_weight = sum(
            s.duration_seconds for s in scenes
        )

        total_frames = round(duration * FPS)

        if total_frames < len(scenes):
            raise ValueError("Audio too short")

        images_used = 0

        with render_lock:

            with tempfile.TemporaryDirectory(
                prefix="cinematic_",
                dir=TEMP
            ) as working_dir:

                folder = Path(working_dir)

                (folder / "fonts").symlink_to(
                    FONTS,
                    target_is_directory=True
                )

                rendered = []

                assigned_frames = 0

                cumulative_weight = 0

                for i, scene in enumerate(scenes):

                    cumulative_weight += (
                        scene.duration_seconds
                    )

                    if i == len(scenes) - 1:

                        end_frame = total_frames

                    else:

                        end_frame = round(
                            total_frames *
                            cumulative_weight /
                            total_weight
                        )

                    frames = end_frame - assigned_frames

                    if frames < 1:
                        raise ValueError(
                            "Scene duration too short"
                        )

                    assigned_frames = end_frame

                    clip, used = render_scene(
                        scene,
                        frames,
                        folder,
                        len(scenes)
                    )

                    rendered.append(clip)

                    images_used += int(used)

                concat_file = folder / "concat.txt"

                concat_file.write_text(
                    "\n".join(
                        f"file '{p.name}'"
                        for p in rendered
                    ),
                    encoding="utf-8"
                )

                combined = folder / "combined.mp4"

                run([

                    FFMPEG,

                    "-y",

                    "-f", "concat",

                    "-safe", "0",

                    "-i", concat_file.name,

                    "-c", "copy",

                    combined.name

                ], cwd=str(folder))

                final_path = OUTPUT / (
                    f"viral_video_{request.project_id}.mp4"
                )

                temporary_final = (
                    folder / "final.mp4"
                )

                command = [

                    FFMPEG,

                    "-y",

                    "-i", str(combined),

                    "-i", str(audio)

                ]

                # Music is optional and only used
                # when explicitly supplied.

                if request.music_path:

                    music = resolve_media(
                        request.music_path,
                        "music"
                    )

                    command += [

                        "-stream_loop", "-1",

                        "-i", str(music),

                        "-filter_complex",

                        "[1:a]loudnorm=I=-16:TP=-2:LRA=7,"
                        "aresample=48000[v];"
                        "[2:a]aresample=48000,volume=0.08[m];"
                        "[v][m]amix=inputs=2:duration=first:"
                        "normalize=0,"
                        "alimiter=limit=0.85[a]",

                        "-map", "0:v:0",

                        "-map", "[a]"

                    ]

                else:

                    command += [

                        "-map", "0:v:0",

                        "-map", "1:a:0",

                        "-af",
                        "loudnorm=I=-16:TP=-2:LRA=7"

                    ]

                command += [

                    "-c:v", "copy",

                    "-c:a", "aac",

                    "-ar", "48000",

                    "-b:a", "192k",

                    "-shortest",

                    "-movflags", "+faststart",

                    str(temporary_final)

                ]

                run(command)

                temporary_final.replace(final_path)

        return {

            "status": "VIDEO_RENDERED",

            "renderer_version": "2.0",

            "project_id": request.project_id,

            "video_title": request.video_title,

            "video_path":
                f"/files/output/{final_path.name}",

            "duration_seconds":
                round(duration, 2),

            "resolution": "1080x1920",

            "fps": FPS,

            "total_scenes": len(scenes),

            "images_used": images_used,

            "fallback_scenes":
                len(scenes) - images_used,

            "music_used":
                bool(request.music_path),

            "publishing_status": "PENDING_REVIEW"

        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
