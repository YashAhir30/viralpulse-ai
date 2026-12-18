from pathlib import Path
from threading import Lock

from fastapi import FastAPI
from pydantic import BaseModel, Field

import requests
import json
import time
import re


app = FastAPI(
    title="ViralPulse Smart Visual Search"
)

ROOT = Path.home() / "viralpulse-ai"

ATTRIBUTIONS = ROOT / "media" / "attributions"

ATTRIBUTIONS.mkdir(
    parents=True,
    exist_ok=True
)

OPENVERSE_URL = "https://api.openverse.org/v1/images/"

ALLOWED_LICENSES = {"cc0", "pdm", "by"}

HEADERS = {
    "User-Agent": "ViralPulseAI/1.0"
}

search_lock = Lock()

last_request_time = 0
blocked_until = 0


class SearchRequest(BaseModel):

    project_id: str

    scene_number: int

    search_keyword: str

    alternative_keywords: list[str] = Field(
        default_factory=list
    )

    excluded_image_urls: list[str] = Field(
        default_factory=list
    )


def tokenize(text):

    return set(
        re.findall(
            r"[a-zA-Z0-9]+",
            str(text).lower()
        )
    )


def calculate_score(image, keyword):

    license_name = str(
        image.get("license") or ""
    ).lower()

    if license_name not in ALLOWED_LICENSES:
        return -1

    if image.get("mature"):
        return -1

    url = str(image.get("url") or "")

    if not url.startswith("https://"):
        return -1

    width = image.get("width") or 0
    height = image.get("height") or 0

    if width < 640 or height < 480:
        return -1

    title = image.get("title") or ""

    tags = " ".join(
        str(tag.get("name") or "")
        for tag in (image.get("tags") or [])
        if isinstance(tag, dict)
    )

    query_words = tokenize(keyword)

    image_words = tokenize(title + " " + tags)

    common_words = query_words & image_words

    if not common_words:
        return -1

    relevance = (
        len(common_words) /
        max(len(query_words), 1)
    )

    if relevance < 0.5:
        return -1

    score = relevance * 70

    if width >= 1080:
        score += 10

    if height >= 1080:
        score += 10

    if height >= width:
        score += 5

    if license_name == "cc0":
        score += 5

    return round(score, 2)


def search_openverse(keyword):

    global last_request_time
    global blocked_until

    with search_lock:

        if time.monotonic() < blocked_until:
            return [], "API_RATE_LIMITED"

        elapsed = (
            time.monotonic() -
            last_request_time
        )

        if elapsed < 5:
            time.sleep(5 - elapsed)

        try:

            response = requests.get(

                OPENVERSE_URL,

                params={
                    "q": keyword,
                    "page_size": 15,
                    "license": "cc0,pdm,by",
                    "mature": "false"
                },

                headers=HEADERS,

                timeout=25

            )

            if response.status_code == 429:

                try:
                    cooldown = max(
                        60,
                        int(
                            response.headers.get(
                                "Retry-After", "60"
                            )
                        )
                    )
                except ValueError:
                    cooldown = 300

                blocked_until = (
                    time.monotonic() + cooldown
                )

                return [], "API_RATE_LIMITED"

            response.raise_for_status()

            return (
                response.json().get("results", []),
                None
            )

        except (requests.RequestException, ValueError) as error:

            return [], str(error)

        finally:

            last_request_time = time.monotonic()


@app.get("/health")
def health():

    return {
        "status": "VISUAL_SEARCH_READY",
        "provider": "Openverse",
        "max_keywords_per_scene": 4
    }


@app.post("/search")
def smart_search(request: SearchRequest):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}",
        request.project_id
    ):

        return {
            "status": "INVALID_PROJECT_ID",
            "image_url": None
        }

    if request.scene_number < 1:

        return {
            "status": "INVALID_SCENE_NUMBER",
            "image_url": None
        }

    keywords = list(dict.fromkeys(

        str(k).strip()

        for k in [
            request.search_keyword,
            *request.alternative_keywords
        ]

        if str(k).strip()

    ))[:4]

    attempted_keywords = []
    errors = []

    best_image = None
    best_score = -1
    best_keyword = None

    excluded_urls = set(
        request.excluded_image_urls
    )

    # Avoid duplicate visuals within one video.

    for path in ATTRIBUTIONS.glob(
        f"{request.project_id}_scene_*.json"
    ):

        try:

            previous = json.loads(
                path.read_text(encoding="utf-8")
            )

            if (
                previous.get("scene_number") !=
                request.scene_number
            ):

                excluded_urls.add(
                    previous.get("image_url")
                )

        except (OSError, ValueError):

            continue

    # Try primary and alternative search keywords.

    for keyword in keywords:

        attempted_keywords.append(keyword)

        results, error = search_openverse(keyword)

        if error:

            errors.append(error)

            if error == "API_RATE_LIMITED":
                break

            continue

        for image in results:

            if image.get("url") in excluded_urls:
                continue

            score = calculate_score(
                image,
                keyword
            )

            if score > best_score:

                best_score = score
                best_image = image
                best_keyword = keyword

        if best_score >= 75:
            break

    # Fallback when suitable image is unavailable.

    if best_image is None or best_score < 45:

        return {
            "project_id": request.project_id,

            "scene_number": request.scene_number,

            "status": "USE_MOTION_GRAPHICS",

            "image_url": None,

            "attempted_keywords": attempted_keywords,

            "search_errors": errors,

            "reason": "No suitable image found"
        }

    # Prepare selected image metadata.

    result = {

        "project_id": request.project_id,

        "scene_number": request.scene_number,

        "status": "IMAGE_FOUND",

        "image_url": best_image.get("url"),

        "thumbnail_url": best_image.get("thumbnail"),

        "image_title": best_image.get("title"),

        "image_width": best_image.get("width"),

        "image_height": best_image.get("height"),

        "creator": best_image.get("creator"),

        "creator_url": best_image.get("creator_url"),

        "license": best_image.get("license"),

        "license_url": best_image.get("license_url"),

        "source_url": best_image.get(
            "foreign_landing_url"
        ),

        "attribution": best_image.get("attribution"),

        "matched_keyword": best_keyword,

        "visual_relevance_score": best_score,

        "attempted_keywords": attempted_keywords,

        "search_errors": errors,

        "visual_usage": "ILLUSTRATIVE",

        "license_review_required": True
    }

    attribution_path = ATTRIBUTIONS / (
        f"{request.project_id}_"
        f"scene_{request.scene_number}.json"
    )

    attribution_path.write_text(

        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"
    )

    return result
