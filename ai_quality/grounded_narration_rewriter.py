import json
import copy

from autonomous_narration_rewriter import (
    MEDIA,
    REPORTS,
    HINDI_MODEL,
    ask_ai,
    test_narration,
    checksum,
    save_json
)

BASE = "MLX_FULL_STORY_001_HINDI"
R1 = BASE + "_R1"
R2 = BASE + "_R2"

JOBS = MEDIA / "motion_jobs"

target = JOBS / (R2 + ".json")

if target.exists():
    raise SystemExit("REVISION_LIMIT_REACHED")

if not HINDI_MODEL.is_file():
    raise SystemExit("HINDI_MODEL_MISSING")


def load(path):
    return json.loads(path.read_text())


original = load(JOBS / (BASE + ".json"))

previous = load(REPORTS / (
    R1 + "_improvement_decision.json"
))

if previous.get("decision") != (
    "NARRATION_IMPROVEMENT_REQUIRED"
):
    raise SystemExit("INVALID_PREVIOUS_DECISION")

if previous.get("engagement_score") != 79:
    raise SystemExit("REVIEW_SCORE_CHANGED")

if previous.get("technical_defects"):
    raise SystemExit("TECHNICAL_REPAIR_REQUIRED")

if previous.get("visual_followup_count") != 0:
    raise SystemExit("VISUAL_FOLLOWUP_REQUIRED")

previous_video = MEDIA / "previews" / (
    R1 + "_captioned.mp4"
)

if checksum(previous_video) != previous.get(
    "captioned_video_sha256"
):
    raise SystemExit("PREVIOUS_VIDEO_CHANGED")

technical = load(REPORTS / (
    BASE + "_preview_quality.json"
))

scenes = original["generated_scenes"]

if len(scenes) != 5:
    raise SystemExit("EXPECTED_FIVE_SCENES")

source_hashes = []

for number, scene in enumerate(scenes, 1):

    if scene["scene_number"] != number:
        raise SystemExit("INVALID_SCENE_ORDER")

    digest = checksum(
        MEDIA / scene["video_path"].removeprefix(
            "/files/"
        )
    )

    if digest != technical[
        "scene_reports"
    ][number - 1]["sha256"]:
        raise SystemExit("SOURCE_VIDEO_CHANGED")

    source_hashes.append(digest)

choices = [
    [
        "ये तितली कहाँ ले जाएगी?",
        "इस सुनहरी तितली का क्या राज़ है?"
    ],
    [
        "लोमड़ी उसके पीछे चल पड़ी।",
        "जिज्ञासा उसे जंगल में ले गई।"
    ],
    [
        "रास्ते में था एक जादुई पुल।",
        "आगे था नदी पर बना पुल।"
    ],
    [
        "आगे चमका एक सुनहरा रत्न।",
        "जंगल में मिला चमकता रत्न।"
    ],
    [
        "सफर में मिला एक अनोखा संसार।",
        "आखिर सामने था जादुई संसार।"
    ]
]

prompt = f"""
Select the best Hindi narration combination
for a five-scene fantasy short.

The visual story is:
1. Fox discovers a golden butterfly.
2. Fox follows butterfly through forest.
3. Fox is on a wooden bridge over river.
4. Fox discovers a glowing golden crystal.
5. Fox overlooks a magical landscape.

The previous revision failed because it
invented unrelated events.

Choose exactly ONE existing line per scene.

Options:
{json.dumps(choices, ensure_ascii=False)}

Do not rewrite or combine the options.
Copy selected lines exactly.

Choose for curiosity, natural Hindi,
story continuity and meaningful ending.

Return JSON with:
narrations: exactly five selected lines.
creative_strategy: brief explanation.
"""

result = ask_ai(prompt)

narrations = result["narrations"]

if not isinstance(narrations, list):
    raise SystemExit("INVALID_AI_RESPONSE")

if len(narrations) != 5:
    raise SystemExit("INVALID_NARRATION_COUNT")

timings = []

for i, text in enumerate(narrations):

    if text not in choices[i]:
        raise SystemExit(
            f"UNSUPPORTED_NARRATION_SCENE_{i+1}"
        )

    seconds = test_narration(
        text,
        float(scenes[i]["duration_seconds"])
    )

    timings.append(seconds)

    print(
        "SCENE:", i + 1,
        "| TTS:", seconds,
        "| NARRATION:", text,
        flush=True
    )

revised = copy.deepcopy(original)

revised["project_id"] = R2
revised["source_project_id"] = BASE
revised["previous_revision_id"] = R1
revised["revision_number"] = 2

revised["status"] = "PROJECT_GENERATED"
revised["generation_profile"] = "BENCHMARK"

revised["publishing_eligible"] = False
revised["publishing_status"] = "BLOCKED"

for field in [
    "fingerprint",
    "audio_ready",
    "audio_error",
    "audio_scenes",
    "voiceover_path",
    "background_music_path",
    "sound_effects_path",
    "final_audio_path",
    "audio_duration_seconds",
    "motion_duration_matches",
    "sound_effects_report"
]:
    revised.pop(field, None)

if "project_id" in revised["project"]:
    revised["project"]["project_id"] = R2

for i, text in enumerate(narrations):

    revised["generated_scenes"][i][
        "voiceover"
    ] = text

    revised["project"]["scenes"][i][
        "voiceover"
    ] = text

report = {
    "project_id": R2,
    "source_project_id": BASE,
    "status": "NARRATION_REVISION_READY",
    "revision_number": 2,
    "maximum_revisions": 2,
    "revision_budget_exhausted": True,
    "selection_method": "AI_GROUNDED_SELECTION",
    "narrations": narrations,
    "tested_narration_durations": timings,
    "source_video_hashes": source_hashes,
    "creative_strategy": result.get(
        "creative_strategy"
    ),
    "publishing_eligible": False,
    "publishing_status": "BLOCKED"
}

with target.open("x") as file:
    json.dump(
        revised,
        file,
        indent=2,
        ensure_ascii=False
    )

save_json(
    REPORTS / (R2 + "_narration_revision.json"),
    report
)

print(json.dumps(
    report,
    indent=2,
    ensure_ascii=False
))

print("FINAL_REVISION_CREATED")
print("ORIGINAL_VIDEOS_PRESERVED")
print("REVISION_BUDGET_EXHAUSTED")
print("PUBLISHING_BLOCKED")
