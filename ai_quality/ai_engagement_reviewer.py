import json
import sys
import re
import hashlib
import urllib.request

from ai_visual_reviewer import (
    MEDIA,
    OLLAMA,
    get_json
)

from ai_visual_reviewer_v2 import (
    wait_for_resources,
    checksum
)

MODEL = "qwen3:4b"

WEIGHTS = {
    "hook": 25,
    "storytelling": 20,
    "retention_potential": 20,
    "emotional_impact": 15,
    "ending": 10,
    "audience_relevance": 10
}

SCHEMA = {
    "type": "object",
    "properties": {
        **{
            key: {
                "type": "object",
                "properties": {
                    "score": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": maximum
                    },
                    "reason": {
                        "type": "string"
                    }
                },
                "required": ["score", "reason"],
                "additionalProperties": False
            }
            for key, maximum in WEIGHTS.items()
        },
        "top_improvement": {
            "type": "string"
        },
        "suggested_hook": {
            "type": "string"
        }
    },
    "required": list(WEIGHTS) + [
        "top_improvement",
        "suggested_hook"
    ],
    "additionalProperties": False
}


def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        )
    )

    temporary.replace(path)


def ask_ai(prompt, diagnostic_path):

    last_error = None

    for attempt in range(1, 4):

        wait_for_resources()

        loaded = get_json(
            OLLAMA + "/api/ps"
        ).get("models", [])

        if loaded:
            raise RuntimeError(
                "UNLOAD_OTHER_OLLAMA_MODELS_FIRST"
            )

        print(
            "ENGAGEMENT_REVIEW_ATTEMPT:",
            attempt,
            flush=True
        )

        payload = {
            "model": MODEL,
            "stream": False,
            "think": False,
            "format": SCHEMA,
            "keep_alive": 0,
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 1600
            },
            "messages": [{
                "role": "user",
                "content": prompt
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

        raw = result.get(
            "message", {}
        ).get("content", "")

        save_json(diagnostic_path, {
            "attempt": attempt,
            "done_reason": result.get("done_reason"),
            "eval_count": result.get("eval_count"),
            "raw_response": raw
        })

        try:

            if not result.get("done"):
                raise ValueError("INCOMPLETE_RESPONSE")

            if result.get("done_reason") == "length":
                raise ValueError("TRUNCATED_RESPONSE")

            review = json.loads(raw)

            if not isinstance(review, dict):
                raise ValueError("INVALID_RESPONSE")

            for field, maximum in WEIGHTS.items():

                item = review[field]

                score = item["score"]
                reason = item["reason"]

                if (
                    type(score) is not int
                    or not 0 <= score <= maximum
                ):
                    raise ValueError(
                        "INVALID_SCORE: " + field
                    )

                if (
                    not isinstance(reason, str)
                    or not reason.strip()
                ):
                    raise ValueError("MISSING_REASON")

            for field in [
                "top_improvement",
                "suggested_hook"
            ]:

                if (
                    not isinstance(review[field], str)
                    or not review[field].strip()
                ):
                    raise ValueError(
                        "INVALID_FIELD: " + field
                    )

            return review

        except (
            ValueError, KeyError, TypeError
        ) as error:

            last_error = str(error)

            print(
                "INVALID_AI_RESPONSE:",
                last_error,
                flush=True
            )

    raise RuntimeError(
        "ENGAGEMENT_REVIEW_FAILED: "
        + str(last_error)
    )


def main(project_id):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", project_id
    ):
        raise RuntimeError("INVALID_PROJECT_ID")

    folder = MEDIA / "quality_reports"

    job_path = MEDIA / "motion_jobs" / (
        project_id + ".json"
    )

    video = MEDIA / "previews" / (
        project_id + "_captioned.mp4"
    )

    visual_path = folder / (
        project_id + "_ai_visual_review_v2.json"
    )

    job = json.loads(job_path.read_text())

    visual = json.loads(
        visual_path.read_text()
    )

    if visual.get("status") != "AI_VISUAL_REVIEW_COMPLETED":
        raise RuntimeError("VISUAL_REVIEW_NOT_APPROVED")

    if visual.get("recommended_actions") != []:
        raise RuntimeError("VISUAL_FOLLOWUP_REQUIRED")

    video_hash = checksum(video)

    if visual.get("video_sha256") != video_hash:
        raise RuntimeError("VIDEO_HASH_MISMATCH")

    scenes = job["generated_scenes"]

    reviews = visual["scene_reviews"]

    if len(scenes) != 5 or len(reviews) != 5:
        raise RuntimeError("INCOMPLETE_PROJECT")

    if visual.get("scenes_reviewed") != 5:
        raise RuntimeError("INCOMPLETE_REVIEW")

    source_hashes = []

    story = []

    for number, (scene, review) in enumerate(
        zip(scenes, reviews), 1
    ):

        if (
            scene["scene_number"] != number
            or review["scene_number"] != number
        ):
            raise RuntimeError("INVALID_SCENE_ORDER")

        from pathlib import Path

        source = Path(
            scene["local_video_path"]
        ).resolve()

        if not source.is_relative_to(
            MEDIA.resolve()
        ):
            raise RuntimeError("INVALID_MEDIA_PATH")

        source_hashes.append(checksum(source))

        story.append({
            "scene": number,
            "duration": scene["duration_seconds"],
            "narration": scene.get("voiceover", ""),
            "planned_action": scene["motion_prompt"],
            "sampled_visual_observation": review[
                "prompt_relevance"
            ]["evidence"]
        })

    fingerprint = hashlib.sha256(
        json.dumps([
            video_hash,
            checksum(job_path),
            *source_hashes,
            visual["review_model"],
            "reviewer_v2"
        ]).encode()
    ).hexdigest()

    if fingerprint != visual.get("fingerprint"):
        raise RuntimeError("VISUAL_REVIEW_INPUT_CHANGED")

    title = job["project"].get("title", "")

    language = job["project"].get("language", "")

    prompt = f"""
You are a strict short-form content story reviewer.

Title: {title}
Narration language: {language}
Target audience: General Indian short-video viewers.

Evaluate this sequence:

{json.dumps(story, ensure_ascii=False)}

Score each category within its maximum:

{json.dumps(WEIGHTS)}

Hook: curiosity in the first three seconds.
Storytelling: clear beginning, progression and payoff.
Retention potential: reasons to continue watching.
Emotional impact: emotional connection or wonder.
Ending: satisfying and meaningful resolution.
Audience relevance: accessibility and appeal to
the intended audience.

Be critical. Do not give high scores merely because
the images are visually attractive.

Distinguish planned action from observed content.
Visual observations are from sampled frames only.

Do not claim to have watched continuous motion,
heard audio, checked current trends or measured
actual audience engagement.

Give one short reason for every score.
Suggest one specific improvement.

Suggest a short alternative opening hook in the
narration language that fits the existing visuals.

Do not invent audience statistics or predicted views.
Return only complete JSON matching the schema.
"""

    print("INPUTS_VALIDATED", flush=True)

    review = ask_ai(
        prompt,
        folder / (
            project_id + "_engagement_diagnostic.json"
        )
    )

    total = sum(
        review[key]["score"]
        for key in WEIGHTS
    )

    if total >= 85:
        decision = "STRONG_CONTENT_CANDIDATE"

    elif total >= 70:
        decision = "MINOR_IMPROVEMENTS_RECOMMENDED"

    elif total >= 50:
        decision = "STORY_IMPROVEMENT_REQUIRED"

    else:
        decision = "MAJOR_STORY_REVISION_REQUIRED"

    report = {
        "project_id": project_id,
        "review_model": MODEL,
        "review_method": "SCRIPT_AND_SAMPLED_VISUAL_EVIDENCE",
        "video_sha256": video_hash,
        "visual_review_sha256": checksum(visual_path),
        "status": "ENGAGEMENT_REVIEW_COMPLETED",
        "category_weights": WEIGHTS,
        "category_reviews": {
            key: review[key]
            for key in WEIGHTS
        },
        "engagement_score": total,
        "maximum_score": 100,
        "decision": decision,
        "top_improvement": review["top_improvement"],
        "suggested_hook": review["suggested_hook"],
        "actual_engagement_measured": False,
        "audio_quality_verified": False,
        "automatic_regeneration_authorized": False,
        "publishing_eligible": False,
        "publishing_status": "BLOCKED"
    }

    output = folder / (
        project_id + "_engagement_review.json"
    )

    save_json(output, report)

    print(json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ))

    print("REPORT_SAVED:", output)
    print("AI_ENGAGEMENT_REVIEW_FINISHED")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit("PROJECT_ID_REQUIRED")

    main(sys.argv[1])
