import sys
import subprocess
import tempfile
import importlib.util

from pathlib import Path

ROOT = Path.home() / "viralpulse-ai"
FASTVIDEO = ROOT / "FastVideo"

SCRIPT = FASTVIDEO / (
    "examples/inference/basic/"
    "mlx_wan_prompt_to_video.py"
)


def encode_only(prompt, destination):

    import numpy as np

    from mlx_low_memory_encoder import (
        encode_low_memory
    )

    data = encode_low_memory(prompt)

    if data.shape != (1, 512, 4096):
        raise RuntimeError("INVALID_EMBEDDING_SHAPE")

    if not np.isfinite(data).all():
        raise RuntimeError("INVALID_EMBEDDINGS")

    if not np.any(data):
        raise RuntimeError("EMPTY_EMBEDDINGS")

    np.save(destination, data)

    print("LOW_MEMORY_ENCODING_COMPLETED",
          flush=True)


def main():

    args = sys.argv[1:]

    def argument(name):
        return args[args.index(name) + 1]

    prompt = argument("--prompt")

    model = Path(
        argument("--model-root")
    ).resolve()

    output = Path(
        argument("--output-path")
    ).resolve()

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        prefix=".prompt_",
        dir=output.parent
    ) as folder:

        embedding_file = (
            Path(folder) / "embeddings.npy"
        )

        print("LOW_MEMORY_ENCODER_STARTED",
              flush=True)

        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--encode-only",
                prompt,
                str(embedding_file)
            ],
            check=True
        )

        print("ENCODER_PROCESS_RELEASED",
              flush=True)

        import numpy as np

        embeddings = np.load(
            embedding_file,
            allow_pickle=False
        )

        spec = importlib.util.spec_from_file_location(
            "fastmetal_entrypoint", SCRIPT
        )

        engine = importlib.util.module_from_spec(
            spec
        )

        sys.modules[spec.name] = engine

        spec.loader.exec_module(engine)

        cache = Path(folder) / "validated_cache.npy"

        fingerprint = engine._prompt_cache_fingerprint(
            model_root=model,
            prompt=prompt,
            max_sequence_length=512,
            dtype_arg="bf16"
        )

        if not engine.save_prompt_cache(
            cache, embeddings, fingerprint
        ):
            raise RuntimeError("CACHE_SAVE_FAILED")

        loaded = engine.load_prompt_cache(
            cache, fingerprint
        )

        if loaded is None or not np.array_equal(
            loaded, embeddings
        ):
            raise RuntimeError("CACHE_VALIDATION_FAILED")

        def block_full_encoder(*args, **kwargs):

            raise RuntimeError(
                "FULL_WEIGHT_ENCODER_BLOCKED"
            )

        engine.encode_prompt = block_full_encoder

        engine.encode_prompt_subprocess = (
            block_full_encoder
        )

        print("EMBEDDING_CACHE_VERIFIED",
              flush=True)

        print("FULL_WEIGHT_ENCODER_DISABLED",
              flush=True)

        sys.argv = [
            str(SCRIPT),
            *args,
            "--text-encoder-dtype", "bf16",
            "--prompt-embeds-cache", str(cache)
        ]

        engine.main()

        if not output.is_file():
            raise RuntimeError("VIDEO_NOT_CREATED")

        print("AUTOMATIC_MLX_SCENE_GENERATED",
              flush=True)


if __name__ == "__main__":

    if len(sys.argv) > 1 and (
        sys.argv[1] == "--encode-only"
    ):
        encode_only(sys.argv[2], sys.argv[3])

    else:
        main()
