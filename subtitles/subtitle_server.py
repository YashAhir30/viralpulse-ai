from pathlib import Path
from threading import Lock
import subprocess
import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from faster_whisper import WhisperModel


app = FastAPI(title="ViralPulse Subtitle Engine")

ROOT = Path.home() / "viralpulse-ai"
MEDIA = ROOT / "media"

OUTPUT = MEDIA / "output"
FINAL = MEDIA / "final"
SUBTITLES = MEDIA / "subtitles"
FONTS = MEDIA / "fonts"

FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"

for folder in [FINAL, SUBTITLES, FONTS]:
    folder.mkdir(parents=True, exist_ok=True)


print("Loading Whisper model...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

model_lock = Lock()

print("Subtitle Engine Ready!")


class SubtitleRequest(BaseModel):

    project_id: str
    video_path: str


def resolve_video(path):

    if path.startswith("/files/"):
        path = path[len("/files/"):]

    video = (MEDIA / path).resolve()

    if not video.is_relative_to(OUTPUT.resolve()):
        raise ValueError("Invalid video path")

    if not video.is_file():
        raise FileNotFoundError(
            f"Video not found: {video}"
        )

    if video.suffix.lower() != ".mp4":
        raise ValueError("Expected MP4 video")

    return video


def ass_time(seconds):

    cs = max(0, round(seconds * 100))

    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)

    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def clean_text(text):

    return (
        text.replace("\\", " ")
        .replace("{", "")
        .replace("}", "")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


def create_groups(segments):

    groups = []

    for segment in segments:

        words = list(segment.words or [])

        if not words:

            if segment.text.strip():

                groups.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip()
                })

            continue

        for i in range(0, len(words), 4):

            chunk = words[i:i + 4]

            groups.append({

                "start": chunk[0].start,

                "end": chunk[-1].end,

                "text": " ".join(
                    w.word.strip()
                    for w in chunk
                )
            })

    return groups


def write_ass(groups, path):

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Devanagari,78,&H0000E7FF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,90,90,410,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]

    for group in groups:

        if group["end"] <= group["start"]:
            continue

        start = ass_time(group["start"])
        end = ass_time(group["end"])

        text = clean_text(group["text"])

        animation = (
            r"{\fad(60,60)\fscx95\fscy95"
            r"\t(0,120,\fscx100\fscy100)}"
        )

        lines.append(
            f"Dialogue: 0,{start},{end},"
            f"Default,,0,0,0,,{animation}{text}\n"
        )

    path.write_text(
        "".join(lines),
        encoding="utf-8"
    )


@app.get("/health")
def health():

    return {
        "status": "SUBTITLE_ENGINE_READY",
        "model": "whisper-small",
        "device": "cpu",
        "ffmpeg_available": Path(FFMPEG).is_file(),
        "font_available": (
            FONTS / "NotoSansDevanagari.ttf"
        ).is_file()
    }


@app.post("/enhance")
def enhance(request: SubtitleRequest):

    try:

        project_id = request.project_id

        if not re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}",
            project_id
        ):
            raise ValueError("Invalid project ID")

        video = resolve_video(
            request.video_path
        )

        ass_path = (
            SUBTITLES / f"{project_id}.ass"
        )

        final_path = (
            FINAL / f"enhanced_{project_id}.mp4"
        )

        print("Transcribing:", video.name)

        with model_lock:

            segments, info = model.transcribe(
                str(video),
                task="transcribe",
                word_timestamps=True,
                vad_filter=True,
                beam_size=5,
                condition_on_previous_text=False
            )

            segments = list(segments)

        # Verify spoken language

        if (
            info.language != "hi"
            or info.language_probability < 0.65
        ):

            return {

                "status":
                    "LANGUAGE_REVIEW_REQUIRED",

                "project_id":
                    project_id,

                "detected_language":
                    info.language,

                "language_probability":
                    round(info.language_probability, 3),

                "publishing_status":
                    "BLOCKED"
            }

        groups = create_groups(segments)

        if not groups:
            raise ValueError("No speech detected")

        write_ass(groups, ass_path)

        print("Rendering Hindi subtitles...")

        subtitle_filter = (
            f"ass=subtitles/{ass_path.name}"
            ":fontsdir=fonts"
        )

        command = [
            FFMPEG,
            "-y",
            "-i", str(video),
            "-vf", subtitle_filter,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "19",
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(final_path)
        ]

        subprocess.run(
            command,
            cwd=str(MEDIA),
            check=True,
            capture_output=True,
            text=True
        )

        return {

            "status": "SUBTITLED_VIDEO_READY",

            "project_id": project_id,

            "video_path":
                f"/files/final/{final_path.name}",

            "subtitle_path":
                f"/files/subtitles/{ass_path.name}",

            "detected_language":
                info.language,

            "language_probability":
                round(info.language_probability, 3),

            "caption_groups":
                len(groups),

            "transcription":
                " ".join(
                    s.text.strip()
                    for s in segments
                ),

            "publishing_status":
                "PENDING_REVIEW"
        }

    except subprocess.CalledProcessError as error:

        raise HTTPException(
            status_code=500,
            detail=error.stderr[-1500:]
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
