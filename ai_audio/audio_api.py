import math
import json
import re
import wave
import secrets
import sys
import threading
import subprocess
import tempfile
import importlib.util

from array import array
from pathlib import Path

import requests

from fastapi import FastAPI, Header, HTTPException


app = FastAPI(title="ViralPulse Intelligent Audio API")

ROOT = Path.home() / "viralpulse-ai"

OUTPUT = ROOT / "media" / "ai_audio"

OUTPUT.mkdir(parents=True, exist_ok=True)

ENGLISH_MODEL = (
    ROOT / "ai_audio" / "models" /
    "en_US-ljspeech-medium.onnx"
)

API_KEY = (
    ROOT / "ai_generation" / "motion_api.key"
).read_text().strip()

HINDI_URL = "http://127.0.0.1:5001/synthesize"

FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"

FFPROBE = "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe"

RATE = 24000

LOCK = threading.Lock()


def run(command, text=None):

    result = subprocess.run(
        command,
        input=text,
        text=True,
        capture_output=True,
        timeout=120
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr[-3000:])

    return result.stdout


def audio_duration(path):

    result = run([
        FFPROBE,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ])

    return float(result.strip())


def write_wav(path, samples):

    with wave.open(str(path), "wb") as output:

        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(RATE)
        output.writeframes(samples.tobytes())


def silence(path, duration):

    count = round(duration * RATE)

    write_wav(path, array("h", [0]) * count)


def docker_path(path):

    relative = path.relative_to(ROOT / "media")

    return "/files/" + relative.as_posix()


def synthesize(text, language, output):

    if not text.strip():
        raise ValueError("Empty narration")

    if language == "Hindi":

        hindi_model = (
            Path.home() /
            "viralpulse-ai/tts/hi_IN-pratham-medium.onnx"
        )

        if not hindi_model.is_file():
            raise RuntimeError("HINDI_MODEL_MISSING")

        module = (
            "piper_tts"
            if importlib.util.find_spec("piper_tts")
            else "piper"
        )

        run([
            sys.executable,
            "-m", module,
            "-m", str(hindi_model),
            "-f", str(output),
            "--", text
        ])

    elif language == "English":

        module = (
            "piper_tts"
            if importlib.util.find_spec("piper_tts")
            else "piper"
        )

        run([
            sys.executable,
            "-m", module,
            "-m", str(ENGLISH_MODEL),
            "-f", str(output),
            "--", text
        ])

    else:

        raise ValueError("Unsupported language")

    if not output.is_file():
        raise RuntimeError("Voiceover missing")


def fit_narration(source, output, duration):

    original_duration = audio_duration(source)

    if (
        not math.isfinite(original_duration)
        or original_duration <= 0
    ):
        raise RuntimeError("Invalid voiceover")

    target = max(0.1, duration - 0.15)

    speed = max(1.0, original_duration / target)

    # Avoid unnatural fast narration.

    if speed > 1.20:

        raise ValueError(
            "Narration too long for scene: "
            f"{original_duration:.2f}s "
            f"for {duration}s scene"
        )

    adjusted = output.with_name(
        output.stem + "_adjusted.wav"
    )

    run([
        FFMPEG,
        "-y", "-v", "error",
        "-i", str(source),
        "-af", f"atempo={speed:.6f}",
        "-ar", str(RATE),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(adjusted)
    ])

    if audio_duration(adjusted) > duration:

        raise ValueError(
            "Adjusted narration exceeds scene duration"
        )

    # Pad short audio with silence.
    # Narration is never deliberately truncated.

    run([
        FFMPEG,
        "-y", "-v", "error",
        "-i", str(adjusted),
        "-af", f"apad,atrim=duration={duration}",
        "-ar", str(RATE),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(output)
    ])

    adjusted.unlink(missing_ok=True)

    return round(original_duration, 3)


def generate_music(path, duration, mood, category):

    mood = str(mood).lower()

    category = str(category).lower()

    # Preserve quiet ASMR videos.

    if (
        "asmr" in category
        or mood in ["none", "silent", "no music"]
    ):

        silence(path, duration)

        return "NONE"

    if any(x in mood for x in [
        "sad", "emotional", "mystery", "dark"
    ]):

        chords = [
            (220, 261.63, 329.63),
            (174.61, 220, 261.63)
        ]

        profile = "EMOTIONAL_AMBIENT"

    elif any(x in mood for x in [
        "happy", "funny", "upbeat", "joy"
    ]):

        chords = [
            (261.63, 329.63, 392),
            (196, 246.94, 293.66)
        ]

        profile = "UPBEAT_AMBIENT"

    else:

        chords = [
            (130.81, 164.81, 196),
            (146.83, 174.61, 220)
        ]

        profile = "CINEMATIC_AMBIENT"

    samples = array("h")

    for i in range(round(duration * RATE)):

        t = i / RATE

        position = t % 4

        chord = chords[
            int(t / 4) % len(chords)
        ]

        envelope = min(
            1.0,
            t / 0.5,
            (duration - t) / 0.5,
            position / 0.15,
            (4 - position) / 0.15
        )

        tone = sum(
            math.sin(2 * math.pi * f * t)
            for f in chord
        ) / len(chord)

        amplitude = (
            2500 * max(0, envelope) * tone
        )

        samples.append(int(amplitude))

    write_wav(path, samples)

    return profile


def generate_effects(path, scenes, duration):

    samples = array("h", [0]) * round(
        duration * RATE
    )

    effects = []

    offset = 0

    for scene in scenes:

        effect = str(
            scene.get("sound_effect", "")
        ).lower()

        effect_type = "NONE"

        if any(x in effect for x in [
            "magic", "sparkle", "bell", "chime"
        ]):

            effect_type = "CHIME"

        elif any(x in effect for x in [
            "whoosh", "swoosh", "transition"
        ]):

            effect_type = "WHOOSH"

        if effect_type != "NONE":

            start = round(
                (offset + 0.15) * RATE
            )

            length = min(
                round(0.45 * RATE),
                len(samples) - start
            )

            for i in range(max(0, length)):

                t = i / RATE

                envelope = math.sin(
                    math.pi * i / max(1, length)
                )

                if effect_type == "CHIME":

                    tone = math.sin(
                        2 * math.pi * 880 * t
                    )

                else:

                    tone = math.sin(
                        2 * math.pi *
                        (150 * t + 600 * t * t)
                    )

                samples[start + i] = int(
                    tone * envelope * 1800
                )

        effects.append({
            "scene_number": scene["scene_number"],
            "requested_effect": effect,
            "generated_effect": effect_type
        })

        offset += scene["duration_seconds"]

    write_wav(path, samples)

    return effects


def combine_voice(paths, output):

    with wave.open(str(output), "wb") as target:

        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(RATE)

        for path in paths:

            with wave.open(str(path), "rb") as source:

                target.writeframes(
                    source.readframes(
                        source.getnframes()
                    )
                )


def produce_audio(job):

    project_id = str(job.get("project_id", ""))

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}", project_id
    ):

        raise ValueError("Invalid project ID")

    if job.get("status") != "PROJECT_GENERATED":

        raise ValueError("Motion project not ready")

    project = job["project"]

    if project.get("story_valid") is not True:

        raise ValueError("Story not approved")

    scenes = job["generated_scenes"]

    if len(scenes) != 5:

        raise ValueError("Expected five scenes")

    language = project.get("language")

    if language not in [
        "Hindi", "English", "No Narration"
    ]:

        raise ValueError("Invalid language")

    output = OUTPUT / project_id

    output.mkdir(parents=True, exist_ok=True)

    voice_paths = []

    audio_scenes = []

    total_duration = 0.0

    motion_matches = True

    with tempfile.TemporaryDirectory() as temp:

        temp = Path(temp)

        for index, scene in enumerate(scenes, 1):

            if scene["scene_number"] != index:

                raise ValueError("Invalid scene order")

            duration = float(
                scene["duration_seconds"]
            )

            if not 3 <= duration <= 8:

                raise ValueError("Invalid scene duration")

            video_duration = float(
                scene["generated_duration_seconds"]
            )

            if abs(video_duration - duration) > 0.1:

                motion_matches = False

            voice_path = output / (
                f"scene_{index:02d}_voice.wav"
            )

            narration_duration = 0

            if language == "No Narration":

                silence(voice_path, duration)

            else:

                raw = temp / f"raw_{index}.wav"

                synthesize(
                    str(scene.get("voiceover", "")),
                    language,
                    raw
                )

                narration_duration = fit_narration(
                    raw,
                    voice_path,
                    duration
                )

            voice_paths.append(voice_path)

            audio_scenes.append({

                "scene_number": index,

                "start_seconds": total_duration,

                "planned_duration_seconds": duration,

                "actual_video_duration_seconds":
                    video_duration,

                "original_narration_duration":
                    narration_duration,

                "voice_path": docker_path(voice_path)

            })

            total_duration += duration

    voice = output / "full_voiceover.wav"

    music = output / "background_music.wav"

    effects = output / "sound_effects.wav"

    final_audio = output / "final_audio.wav"

    combine_voice(voice_paths, voice)

    music_profile = generate_music(
        music,
        total_duration,
        project.get("background_music_mood", ""),
        project.get(
            "content_category",
            project.get("category", "")
        )
    )

    effects_report = generate_effects(
        effects,
        scenes,
        total_duration
    )

    run([
        FFMPEG,
        "-y", "-v", "error",
        "-i", str(voice),
        "-i", str(music),
        "-i", str(effects),
        "-filter_complex",
        "[0:a]volume=0.8[v];"
        "[v][1:a][2:a]"
        "amix=inputs=3:duration=first:normalize=0",
        "-ar", str(RATE),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(final_audio)
    ])

    result = {

        **job,

        "status": (
            "AUDIO_READY"
            if motion_matches
            else "AUDIO_READY_DURATION_MISMATCH"
        ),

        "audio_ready": True,

        "language": language,

        "narration_required":
            language != "No Narration",

        "audio_duration_seconds":
            round(audio_duration(final_audio), 3),

        "planned_duration_seconds": total_duration,

        "motion_duration_matches": motion_matches,

        "audio_scenes": audio_scenes,

        "music_profile": music_profile,

        "sound_effects_report": effects_report,

        "voiceover_path": docker_path(voice),

        "background_music_path": docker_path(music),

        "sound_effects_path": docker_path(effects),

        "final_audio_path": docker_path(final_audio),

        "publishing_status": "BLOCKED"

    }

    (output / "audio_manifest.json").write_text(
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

        "status": "AUDIO_API_READY",

        "english_model_available":
            ENGLISH_MODEL.is_file(),

        "ffmpeg_available":
            Path(FFMPEG).is_file(),

        "supported_languages": [
            "Hindi",
            "English",
            "No Narration"
        ],

        "music_engine": "PROCEDURAL",

        "sound_effects_engine": "PROCEDURAL"

    }


@app.post("/produce")
def produce(
    job: dict,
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
            detail="Audio engine busy"
        )

    try:

        return produce_audio(job)

    except Exception as error:

        return {

            **job,

            "status": "AUDIO_FAILED",

            "audio_ready": False,

            "audio_error": str(error),

            "publishing_status": "BLOCKED"

        }

    finally:

        LOCK.release()
