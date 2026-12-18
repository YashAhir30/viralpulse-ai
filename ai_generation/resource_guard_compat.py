import json
import time
import subprocess
import urllib.request

from motion_generator import generate_motion_video

COMFY_URL = "http://127.0.0.1:8189"

MIN_AVAILABLE_GB = 4.0

COOLDOWN_SECONDS = 30

CHECK_INTERVAL = 30

MAX_RESOURCE_WAIT = 900


def comfy_request(endpoint, payload=None):

    data = (
        json.dumps(payload).encode("utf-8")
        if payload is not None else None
    )

    request = urllib.request.Request(
        COMFY_URL + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET"
    )

    with urllib.request.urlopen(
        request, timeout=15
    ) as response:

        raw = response.read()

        return json.loads(raw) if raw else {}


def get_memory_pressure():

    value = subprocess.check_output(
        [
            "/usr/sbin/sysctl",
            "-n",
            "kern.memorystatus_vm_pressure_level"
        ],
        text=True,
        timeout=10
    ).strip()

    return int(value)


def get_thermal_state():

    value = subprocess.check_output(
        [
            "/usr/bin/osascript",
            "-l", "JavaScript",
            "-e",
            'ObjC.import("Foundation"); '
            'String($.NSProcessInfo.processInfo.thermalState)'
        ],
        text=True,
        timeout=10
    ).strip()

    return int(value)


def get_resource_status():

    memory = get_memory_pressure()

    thermal = get_thermal_state()

    stats = comfy_request("/system_stats")

    available = (
        stats["system"]["ram_free"] /
        (1024 ** 3)
    )

    memory_names = {
        1: "NORMAL",
        2: "WARNING",
        4: "CRITICAL"
    }

    thermal_names = {
        0: "NOMINAL",
        1: "FAIR",
        2: "SERIOUS",
        3: "CRITICAL"
    }

    allowed = (
        memory == 1
        and thermal in [0, 1]
        and available >= MIN_AVAILABLE_GB
    )

    return {
        "memory_pressure":
            memory_names.get(memory, "UNKNOWN"),

        "thermal_state":
            thermal_names.get(thermal, "UNKNOWN"),

        "available_memory_gb":
            round(available, 2),

        "generation_allowed":
            allowed
    }


def release_comfy_memory():

    queue = comfy_request("/queue")

    if (
        queue.get("queue_running")
        or queue.get("queue_pending")
    ):

        print(
            "COMFYUI_BUSY_MEMORY_RELEASE_SKIPPED",
            flush=True
        )

        return False

    comfy_request(
        "/free",
        {
            "unload_models": True,
            "free_memory": True
        }
    )

    print(
        "COMFYUI_MEMORY_RELEASE_REQUESTED",
        flush=True
    )

    return True


def unload_ollama():

    try:

        subprocess.run(
            ["ollama", "stop", "qwen3:4b"],
            capture_output=True,
            timeout=20,
            check=True
        )

        print(
            "OLLAMA_MODEL_UNLOADED",
            flush=True
        )

    except Exception as error:

        print(
            "OLLAMA_UNLOAD_WARNING:",
            str(error),
            flush=True
        )


def wait_for_resources():

    deadline = (
        time.monotonic() +
        MAX_RESOURCE_WAIT
    )

    consecutive_healthy = 0

    while time.monotonic() < deadline:

        try:

            status = get_resource_status()

            print(
                json.dumps(status),
                flush=True
            )

            queue = comfy_request("/queue")

            idle = not (
                queue.get("queue_running")
                or queue.get("queue_pending")
            )

            if status["generation_allowed"] and idle:

                consecutive_healthy += 1

                if consecutive_healthy >= 2:

                    print(
                        "RESOURCE_CHECK_PASSED",
                        flush=True
                    )

                    return

            else:

                consecutive_healthy = 0

                print(
                    "RESOURCE_COOLDOWN_ACTIVE",
                    flush=True
                )

        except Exception as error:

            consecutive_healthy = 0

            print(
                "RESOURCE_CHECK_WARNING:",
                str(error),
                flush=True
            )

        time.sleep(CHECK_INTERVAL)

    raise RuntimeError(
        "RESOURCE_LIMIT_REACHED: "
        "MacBook resources did not recover."
    )


def guarded_generate_motion_video(
    *args, **kwargs
):

    unload_ollama()

    release_comfy_memory()

    time.sleep(COOLDOWN_SECONDS)

    wait_for_resources()

    print(
        "SAFE_RESOURCE_CONDITIONS_DETECTED",
        flush=True
    )

    try:

        return generate_motion_video(
            *args, **kwargs
        )

    finally:

        try:

            release_comfy_memory()

        except Exception as error:

            print(
                "MEMORY_RELEASE_WARNING:",
                str(error),
                flush=True
            )

        print(
            "SCENE_COOLDOWN_STARTED",
            flush=True
        )

        time.sleep(COOLDOWN_SECONDS)


if __name__ == "__main__":

    try:

        print(
            json.dumps(
                get_resource_status(),
                indent=2
            )
        )

    except Exception as error:

        print(
            json.dumps({
                "status": "RESOURCE_CHECK_FAILED",
                "error": str(error),
                "generation_allowed": False
            }, indent=2)
        )

        raise SystemExit(1)
