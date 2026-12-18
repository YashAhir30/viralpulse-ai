import cv2
import numpy as np
import json
import sys
from pathlib import Path


def check_video(video_path):

    path = Path(video_path)

    cap = cv2.VideoCapture(str(path))

    fps = cap.get(cv2.CAP_PROP_FPS)

    frames = []
    spatial_details = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.resize(
            frame, (144, 256)
        )

        frames.append(frame)

        spatial_details.append(
            float(
                frame.astype(np.float32)
                .std(axis=(0, 1)).mean()
            )
        )

    cap.release()

    if len(frames) < 2 or fps <= 0:

        return {
            "video": path.name,
            "status": "VISUAL_QUALITY_FAILED",
            "issues": ["UNREADABLE_VIDEO"]
        }

    differences = []

    for i in range(1, len(frames)):

        difference = cv2.absdiff(
            frames[i], frames[i - 1]
        )

        differences.append(
            float(difference.mean())
        )

    motion_score = float(
        np.mean(differences)
    )

    detail_score = float(
        np.mean(spatial_details)
    )

    blank_ratio = float(
        np.mean(
            np.array(spatial_details) < 3.0
        )
    )

    frozen_ratio = float(
        np.mean(
            np.array(differences) < 0.1
        )
    )

    issues = []

    if detail_score < 3.0:
        issues.append("SOLID_COLOR_VIDEO")

    if blank_ratio > 0.10:
        issues.append("BLANK_FRAMES")

    if motion_score < 0.15:
        issues.append("INSUFFICIENT_MOTION")

    if frozen_ratio > 0.80:
        issues.append("FROZEN_VIDEO")

    return {
        "video": path.name,
        "frames": len(frames),
        "fps": fps,
        "duration_seconds": round(
            len(frames) / fps, 2
        ),
        "motion_score": round(motion_score, 4),
        "detail_score": round(detail_score, 4),
        "blank_frame_ratio": round(blank_ratio, 4),
        "frozen_frame_ratio": round(frozen_ratio, 4),
        "issues": issues,
        "basic_visual_passed": len(issues) == 0,
        "semantic_quality_verified": False,
        "publishing_eligible": False,
        "status": (
            "BASIC_VISUAL_CHECK_PASSED"
            if not issues
            else "VISUAL_QUALITY_FAILED"
        )
    }


if __name__ == "__main__":

    if len(sys.argv) < 2:
        raise SystemExit("VIDEO_PATH_REQUIRED")

    result = check_video(sys.argv[1])

    print(json.dumps(result, indent=2))

    sys.exit(
        0 if result.get("basic_visual_passed")
        else 1
    )
