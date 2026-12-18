import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from safetensors import safe_open
from transformers import AutoConfig
from transformers import AutoTokenizer
from transformers import UMT5EncoderModel


ROOT = Path.home() / "viralpulse-ai"

MODEL = (
    ROOT / "FastVideo/FastMetal-1.3B-QAD"
)

ENCODER = MODEL / "text_encoder"


def check_resources(initial=False):

    pressure = int(subprocess.check_output(
        ["/usr/sbin/sysctl", "-n",
         "kern.memorystatus_vm_pressure_level"],
        text=True
    ).strip())

    thermal = int(subprocess.check_output(
        ["/usr/bin/osascript", "-l",
         "JavaScript", "-e",
         'ObjC.import("Foundation"); String($.NSProcessInfo.processInfo.thermalState)'],
        text=True
    ).strip())

    free = shutil.disk_usage(ROOT).free / 1024**3

    if (
        pressure != 1
        or thermal >= 2
        or (initial and thermal != 0)
        or free < 10
    ):
        raise RuntimeError(
            f"RESOURCE_PAUSED: pressure={pressure}, "
            f"thermal={thermal}, free={free:.2f} GiB"
        )


def encode_low_memory(prompt, max_length=512):

    started = time.monotonic()

    check_resources(initial=True)

    torch.set_num_threads(4)

    index = json.loads(
        (ENCODER / "model.safetensors.index.json")
        .read_text()
    )["weight_map"]

    config = AutoConfig.from_pretrained(
        ENCODER,
        local_files_only=True
    )

    config._attn_implementation = "eager"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL / "tokenizer",
        local_files_only=True
    )

    print("CREATING_EMPTY_ENCODER", flush=True)

    with torch.device("meta"):

        model = UMT5EncoderModel(config)

    model.eval()

    tokens = tokenizer(
        prompt,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt"
    )

    ids = tokens.input_ids

    print(
        "PROMPT_TOKENS:", ids.shape[1],
        flush=True
    )

    embedding_key = next(
        (
            key for key in [
                "shared.weight",
                "encoder.embed_tokens.weight"
            ]
            if key in index
        ),
        None
    )

    if embedding_key is None:
        raise RuntimeError(
            "EMBEDDING_WEIGHT_NOT_FOUND"
        )

    with safe_open(
        str(ENCODER / index[embedding_key]),
        framework="pt",
        device="cpu"
    ) as weights:

        table = weights.get_slice(embedding_key)

        rows = [
            table[token:token + 1].float()
            for token in ids[0].tolist()
        ]

        embeddings = torch.cat(
            rows, dim=0
        ).unsqueeze(0)

    del rows, table

    print("TOKEN_EMBEDDINGS_READY", flush=True)

    handles = []

    total = len(model.encoder.block)

    def attach_streaming(module, prefix, label):

        names = list(module.state_dict().keys())

        for name in names:

            full_name = prefix + "." + name

            if full_name not in index:
                raise RuntimeError(
                    "MISSING_WEIGHT: " + full_name
                )

        def load_layer(current_module, args):

            check_resources()

            parameters = {}

            for name in names:

                key = prefix + "." + name

                with safe_open(
                    str(ENCODER / index[key]),
                    framework="pt",
                    device="cpu"
                ) as weights:

                    parameters[name] = (
                        weights.get_tensor(key).float()
                    )

            current_module.load_state_dict(
                parameters,
                strict=True,
                assign=True
            )

            print(
                "ENCODING:", label,
                flush=True
            )

        def release_layer(current_module, args, output):

            current_module.to("meta")

        handles.append(
            module.register_forward_pre_hook(
                load_layer
            )
        )

        handles.append(
            module.register_forward_hook(
                release_layer
            )
        )

    for i, block in enumerate(model.encoder.block):

        attach_streaming(
            block,
            f"encoder.block.{i}",
            f"Layer {i + 1}/{total}"
        )

    attach_streaming(
        model.encoder.final_layer_norm,
        "encoder.final_layer_norm",
        "Final normalization"
    )

    try:

        with torch.inference_mode():

            result = model(
                inputs_embeds=embeddings,
                attention_mask=tokens.attention_mask,
                return_dict=True
            ).last_hidden_state

    finally:

        for handle in handles:
            handle.remove()

    if not torch.isfinite(result).all():
        raise RuntimeError("INVALID_EMBEDDINGS")

    if result.abs().max().item() == 0:
        raise RuntimeError("EMPTY_EMBEDDINGS")

    output = torch.zeros(
        (1, max_length, result.shape[-1]),
        dtype=torch.float32
    )

    length = result.shape[1]

    output[:, :length] = (
        result.to(torch.bfloat16).float()
    )

    print(
        "EMBEDDING_SHAPE:",
        list(output.shape),
        flush=True
    )

    print(
        "ENCODE_SECONDS:",
        round(time.monotonic() - started, 2),
        flush=True
    )

    check_resources()

    return output.numpy()


if __name__ == "__main__":

    job = json.loads(
        (
            ROOT /
            "media/mlx_jobs/MLX_API_PILOT_002.json"
        ).read_text()
    )

    scene = job["project"]["scenes"][0]

    prompt = (
        scene["image_prompt"] + ". "
        + scene["motion_prompt"]
    )

    result = encode_low_memory(prompt)

    output = (
        ROOT /
        "media/mlx_tests/low_memory_prompt_test.npy"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    np.save(output, result)

    print("EMBEDDINGS_SAVED:", output)

    print("LOW_MEMORY_ENCODING_PASSED")
