import json
import sys
import re
import hashlib
import base64
import subprocess
import urllib.request

from pathlib import Path

from ai_visual_reviewer import (
    resource_check,
    ROOT,
    MEDIA,
    MODEL,
    OLLAMA,
    FFMPEG
)


import time


def wait_for_resources():

    started = time.monotonic()

    maximum_wait = 900

    while True:

        try:

            resource_check()

            return

        except RuntimeError as error:

            message = str(error)

            if not message.startswith(
                "RESOURCE_PAUSED:"
            ):
                raise

            if "memory=1," not in message:
                raise

            if "thermal=1," not in message:
                raise

            storage = float(
                message.split("storage=")[-1]
            )

            if storage < 10:
                raise

            elapsed = time.monotonic() - started

            if elapsed >= maximum_wait:
                raise RuntimeError(
                    "COOLING_TIMEOUT"
                )

            print(
                "AI_REVIEW_COOLING_DOWN",
                "|", message,
                "| ELAPSED:", round(elapsed),
                flush=True
            )

            time.sleep(20)


RATINGS = ["GOOD", "ISSUE", "UNCERTAIN"]

RATING_SCHEMA = {
    "type": "object",
    "properties": {
        "rating": {
            "type": "string",
            "enum": RATINGS
        },
        "evidence": {
            "type": "string"
        }
    },
    "required": ["rating", "evidence"],
    "additionalProperties": False
}


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def save_report(path, report):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        )
    )

    temporary.replace(path)


def frame(video, timestamp):

    data = subprocess.check_output([
        FFMPEG,
        "-v", "error",
        "-ss", str(timestamp),
        "-i", str(video),
        "-frames:v", "1",
        "-vf", "scale=540:-2",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "2",
        "pipe:1"
    ], timeout=30)

    if not data:
        raise RuntimeError("FRAME_EXTRACTION_FAILED")

    return base64.b64encode(data).decode()


def ask_ai(prompt, images, fields):

    schema = {
        "type": "object",
        "properties": {
            field: RATING_SCHEMA
            for field in fields
        },
        "required": fields,
        "additionalProperties": False
    }

    last_error = None

    for attempt in range(1, 4):

        wait_for_resources()

        payload = {
            "model": MODEL,
            "stream": False,
            "format": schema,
            "keep_alive": 0,
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 1200
            },
            "messages": [{
                "role": "user",
                "content": prompt + (
                    "\nReturn only complete JSON. "
                    "Use one short evidence sentence "
                    "per rating."
                ),
                "images": images
            }]
        }

        request = urllib.request.Request(
            OLLAMA + "/api/chat",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json"
            }
        )

        with urllib.request.urlopen(
            request, timeout=300
        ) as response:

            result = json.load(response)

        try:

            if not result.get("done"):
                raise ValueError("INCOMPLETE_RESPONSE")

            if result.get("done_reason") == "length":
                raise ValueError("TRUNCATED_RESPONSE")

            review = json.loads(
                result["message"]["content"]
            )

            if not isinstance(review, dict):
                raise ValueError("INVALID_RESPONSE")

            if set(review) != set(fields):
                raise ValueError("INVALID_FIELDS")

            for field in fields:

                item = review[field]

                if not isinstance(item, dict):
                    raise ValueError("INVALID_RATING")

                if item.get("rating") not in RATINGS:
                    raise ValueError("INVALID_RATING")

                evidence = item.get("evidence")

                if (
                    not isinstance(evidence, str)
                    or not evidence.strip()
                ):
                    raise ValueError("MISSING_EVIDENCE")

            return review

        except (ValueError, TypeError, KeyError) as error:

            last_error = str(error)

            print(
                "REVIEW_RETRY:", attempt,
                last_error,
                flush=True
            )

    raise RuntimeError(
        "AI_REVIEW_FAILED: " + str(last_error)
    )


def review_scene(scene, images):

    prompt = f"""
You are reviewing two frames of ONE video scene.
Both images belong to the current scene.

Expected visual:
{scene["image_prompt"]}

Expected caption:
{scene.get("voiceover", "")}

Evaluate only these three categories:

prompt_relevance:
Are the expected main objects and setting visible?

visual_quality:
Look for severe distortion, corrupted images,
broken anatomy or distracting visual defects.
Do not penalize intentional background blur.

subtitle_readability:
Check whether the expected caption is visible,
readable and correct in both supplied frames.
If you cannot reliably read Hindi, use UNCERTAIN.

GOOD means no meaningful problem is observed.
ISSUE requires a specific visible defect.
UNCERTAIN means evidence is insufficient.

Never invent a defect.
Do not judge audio or continuous motion.
Do not compare with other scenes.
The evidence must support its rating.
"""

    return ask_ai(
        prompt,
        images,
        [
            "prompt_relevance",
            "visual_quality",
            "subtitle_readability"
        ]
    )


def review_character(reference, current):

    prompt = """
Compare the main character in two images.

Image 1 is the original character reference.
Image 2 is the current scene.

Compare character identity, fur color,
facial appearance and body design.

Ignore background, lighting, camera angle,
pose, temporary occlusion and object positions.

Different scenery does not mean a character error.
A hidden tail is not necessarily a design defect.

GOOD: recognizable same character design.
ISSUE: clear visible identity or design mismatch.
UNCERTAIN: insufficient visible evidence.

Do not evaluate subtitles, story or motion.
Provide specific evidence for your rating.
"""

    result = ask_ai(
        prompt,
        [reference, current],
        ["character_consistency"]
    )

    return result["character_consistency"]


def main(project_id):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", project_id
    ):
        raise RuntimeError("INVALID_PROJECT_ID")

    video = MEDIA / "previews" / (
        project_id + "_captioned.mp4"
    )

    job_path = MEDIA / "motion_jobs" / (
        project_id + ".json"
    )

    job = json.loads(job_path.read_text())
    scenes = job["generated_scenes"]

    if len(scenes) != 5 or not video.is_file():
        raise RuntimeError("PROJECT_NOT_READY")

    source_paths = []

    for number, scene in enumerate(scenes, 1):

        if scene["scene_number"] != number:
            raise RuntimeError("INVALID_SCENE_ORDER")

        path = Path(
            scene["local_video_path"]
        ).resolve()

        if not path.is_relative_to(MEDIA.resolve()):
            raise RuntimeError("INVALID_MEDIA_PATH")

        if not path.is_file():
            raise RuntimeError("SCENE_VIDEO_MISSING")

        source_paths.append(path)

    video_hash = checksum(video)

    fingerprint = hashlib.sha256(
        json.dumps([
            video_hash,
            checksum(job_path),
            *[checksum(p) for p in source_paths],
            MODEL,
            "reviewer_v2"
        ]).encode()
    ).hexdigest()

    folder = MEDIA / "quality_reports"
    folder.mkdir(parents=True, exist_ok=True)

    output = folder / (
        project_id + "_ai_visual_review_v2.json"
    )

    report = {
        "project_id": project_id,
        "review_model": MODEL,
        "reviewer_version": "2.0",
        "fingerprint": fingerprint,
        "video_sha256": video_hash,
        "status": "REVIEW_IN_PROGRESS",
        "scene_reviews": [],
        "semantic_quality_verified": False,
        "audio_quality_verified": False,
        "publishing_eligible": False,
        "publishing_status": "BLOCKED"
    }

    if output.is_file():

        previous = json.loads(output.read_text())

        if previous.get("fingerprint") != fingerprint:
            raise RuntimeError(
                "REVIEW_INPUT_CHANGED"
            )

        report = previous

        print(
            "PRESERVED_REVIEWS:",
            len(report["scene_reviews"])
        )

    wait_for_resources()

    reference = frame(source_paths[0], 1.0)

    offset = 0.0

    completed = len(report["scene_reviews"])

    for i, scene in enumerate(scenes):

        duration = float(scene["duration_seconds"])

        if i < completed:

            offset += duration
            continue

        print(
            "REVIEWING_SCENE:", i + 1,
            flush=True
        )

        images = [
            frame(video, offset + duration * 0.25),
            frame(video, offset + duration * 0.55)
        ]

        review = review_scene(scene, images)

        if i == 0:

            review["character_consistency"] = {
                "rating": "UNCERTAIN",
                "evidence": "Initial character reference."
            }

        else:

            current = frame(source_paths[i], 1.0)

            review["character_consistency"] = (
                review_character(reference, current)
            )

        review["scene_number"] = i + 1

        report["scene_reviews"].append(review)

        save_report(output, report)

        print(
            json.dumps(
                review,
                indent=2,
                ensure_ascii=False
            ),
            flush=True
        )

        offset += duration

    actions = []

    for review in report["scene_reviews"]:

        number = review["scene_number"]

        for field in [
            "prompt_relevance",
            "visual_quality",
            "subtitle_readability",
            "character_consistency"
        ]:

            item = review[field]

            if item["rating"] == "ISSUE":

                action = (
                    "CHECK_CAPTION_RENDERING"
                    if field == "subtitle_readability"
                    else "VERIFY_VISUAL_DEFECT"
                )

                actions.append({
                    "scene_number": number,
                    "category": field,
                    "action": action,
                    "evidence": item["evidence"]
                })

            elif item["rating"] == "UNCERTAIN":

                if (
                    number == 1
                    and field == "character_consistency"
                ):
                    continue

                actions.append({
                    "scene_number": number,
                    "category": field,
                    "action": "ADDITIONAL_REVIEW",
                    "evidence": item["evidence"]
                })

    report["scenes_reviewed"] = len(
        report["scene_reviews"]
    )

    report["recommended_actions"] = actions

    report["status"] = (
        "AI_REVIEW_FOLLOWUP_REQUIRED"
        if actions
        else "AI_VISUAL_REVIEW_COMPLETED"
    )

    report["automatic_regeneration_authorized"] = False

    save_report(output, report)

    print("SCENES_REVIEWED:", report["scenes_reviewed"])
    print("RECOMMENDED_ACTIONS:", len(actions))
    print("STATUS:", report["status"])
    print("REPORT_SAVED:", output)
    print("AI_VISUAL_REVIEW_V2_FINISHED")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit("PROJECT_ID_REQUIRED")

    main(sys.argv[1])
