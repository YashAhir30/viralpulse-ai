import json
import time
import uuid
import random
import argparse
import tempfile
import shutil
import subprocess
import urllib.request
import urllib.error

from pathlib import Path


ROOT = Path.home() / "viralpulse-ai"
MEDIA = ROOT / "media"
IMAGES = MEDIA / "ai_images"
VIDEOS = MEDIA / "ai_videos"

VIDEOS.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://127.0.0.1:8188"

FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"

CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"

MOTION_MODEL = "mm_sd_v15_v2.fp16.safetensors"


def request_json(endpoint, payload=None):

    data = None

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        BASE_URL + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET"
    )

    try:

        with urllib.request.urlopen(
            request, timeout=60
        ) as response:

            return json.load(response)

    except urllib.error.HTTPError as error:

        raise RuntimeError(
            error.read().decode("utf-8")
        ) from error


def generate_motion_video(
    image_prompt,
    motion_prompt,
    negative_prompt="",
    seed=None,
    duration_seconds=3
):

    if seed is None:
        seed = random.randint(1, 2**32 - 1)

    width = 256
    height = 448

    if duration_seconds not in range(3, 9):
        raise ValueError("Duration must be 3 to 8 seconds")

    frames = int(duration_seconds * 8)
    fps = 8

    job_id = uuid.uuid4().hex

    started = time.monotonic()

    positive = (
        image_prompt + ", " +
        motion_prompt +
        ", coherent animation, consistent subject, "
        "cinematic lighting, smooth natural motion"
    )

    negative = (
        "blurry, watermark, text, distorted anatomy, "
        "duplicate subjects, flickering, low quality, "
        + negative_prompt
    )

    if not Path(FFMPEG).is_file():
        raise FileNotFoundError(FFMPEG)

    workflow = {

        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": CHECKPOINT
            }
        },

        "2": {
            "class_type": "ADE_LoadAnimateDiffModel",
            "inputs": {
                "model_name": MOTION_MODEL
            }
        },

        "3": {
            "class_type":
                "ADE_ApplyAnimateDiffModelSimple",
            "inputs": {
                "motion_model": ["2", 0]
            }
        },

        "4": {
            "class_type": "ADE_UseEvolvedSampling",
            "inputs": {
                "model": ["1", 0],
                "m_models": ["3", 0],
                "beta_schedule": "autoselect"
            }
        },

        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": positive,
                "clip": ["1", 1]
            }
        },

        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative,
                "clip": ["1", 1]
            }
        },

        "7": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": frames
            }
        },

        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["4", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["7", 0],
                "seed": seed,
                "steps": 12,
                "cfg": 7,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0
            }
        },

        "9": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["8", 0],
                "vae": ["1", 2]
            }
        },

        "10": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix":
                    "motion_frames/" + job_id,
                "images": ["9", 0]
            }
        }
    }

    # Verify required ComfyUI nodes.

    workflow["11"] = {
        "class_type": "ADE_StandardStaticContextOptions",
        "inputs": {
            "context_length": 8,
            "context_overlap": 2,
            "fuse_method": "pyramid"
        }
    }

    workflow["4"]["inputs"]["context_options"] = ["11", 0]

    for node_type in {
        node["class_type"]
        for node in workflow.values()
    }:

        info = request_json(
            "/object_info/" + node_type
        )

        if node_type not in info:

            raise RuntimeError(
                "Missing ComfyUI node: " + node_type
            )

    print("ALL_REQUIRED_NODES_READY", flush=True)

    # Submit motion generation request.

    result = request_json(
        "/prompt",
        {
            "prompt": workflow,
            "client_id": str(uuid.uuid4())
        }
    )

    prompt_id = result["prompt_id"]

    print(
        "AI_MOTION_GENERATION_STARTED",
        flush=True
    )

    print("Prompt ID:", prompt_id, flush=True)
    print("Seed:", seed, flush=True)

    deadline = time.monotonic() + 3600

    generated_frames = None

    while time.monotonic() < deadline:

        history = request_json(
            "/history/" + prompt_id
        )

        job = history.get(prompt_id)

        if job:

            status = job.get("status", {})

            if status.get("status_str") == "error":

                raise RuntimeError(
                    json.dumps(
                        status,
                        ensure_ascii=False
                    )
                )

            output = (
                job.get("outputs", {})
                   .get("10", {})
                   .get("images", [])
            )

            if status.get("completed"):

                if len(output) != frames:

                    raise RuntimeError(
                        "Unexpected frame count: "
                        + str(len(output))
                    )

                generated_frames = output
                break

        time.sleep(5)

    if not generated_frames:

        raise TimeoutError(
            "Generation not confirmed. "
            "Check ComfyUI queue before retrying."
        )

    print("AI_FRAMES_GENERATED", flush=True)

    output_path = VIDEOS / (
        "ai_motion_" + job_id + ".mp4"
    )

    # Convert generated temporal frames to MP4.

    with tempfile.TemporaryDirectory() as temporary:

        folder = Path(temporary)

        for index, frame in enumerate(
            generated_frames
        ):

            source = (
                IMAGES /
                frame.get("subfolder", "") /
                frame["filename"]
            ).resolve()

            if not source.is_relative_to(
                IMAGES.resolve()
            ):

                raise ValueError("Invalid frame path")

            if not source.is_file():

                raise FileNotFoundError(source)

            shutil.copyfile(
                source,
                folder / f"frame_{index:04d}.png"
            )

        subprocess.run([

            FFMPEG,

            "-y",

            "-framerate", str(fps),

            "-i", str(folder / "frame_%04d.png"),

            "-vf",
            "scale=288:504:flags=lanczos,"
            "pad=288:512:0:4",

            "-c:v", "libx264",

            "-crf", "19",

            "-pix_fmt", "yuv420p",

            "-movflags", "+faststart",

            str(output_path)

        ], check=True)

    if not output_path.is_file():

        raise RuntimeError("Video file missing")

    return {

        "status": "AI_MOTION_VIDEO_GENERATED",

        "provider": "AnimateDiff",

        "generation_mode": "FULL_AI_MOTION",

        "prompt_id": prompt_id,

        "seed": seed,

        "generated_frames": frames,

        "native_width": width,

        "native_height": height,

        "output_width": 288,

        "output_height": 512,

        "fps": fps,

        "duration_seconds": frames / fps,

        "video_path":
            "/files/ai_videos/" + output_path.name,

        "local_video_path": str(output_path),

        "generation_seconds": round(
            time.monotonic() - started, 2
        ),

        "publishing_status": "PENDING_REVIEW"

    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        default=(
            "a small cute rusty robot with glowing "
            "blue eyes holding a yellow flower, "
            "cinematic 3D animation, warm sunset, "
            "futuristic garden"
        )
    )

    parser.add_argument(
        "--motion",
        default=(
            "the robot slowly raises the flower, "
            "petals move gently in the wind, "
            "subtle natural character movement"
        )
    )

    parser.add_argument(
        "--negative",
        default=""
    )

    args = parser.parse_args()

    result = generate_motion_video(
        image_prompt=args.prompt,
        motion_prompt=args.motion,
        negative_prompt=args.negative
    )

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ))
