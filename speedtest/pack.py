"""Weight packs for the browser speed test (speedtest/static/).

The page rebuilds the V2 U-Net in TensorFlow.js and times it. A pack gives it,
for each model width, random weights, the model's output on a fixed input (so
the page can check that it computes the same function as PyTorch) and the
model's cost. The weights are random on purpose: speed does not depend on
their values, and no trained model leaves this machine.

    scripts/capped.sh uv run python -m speedtest.pack --out <dir> [--base64]

writes `<dir>/manifest.json` and the weight files it names. Layout of the
weights: every tensor as little-endian float32, one after another in
`tensors` order, the whole cut into files of at most `chunk_bytes`. Conv
kernels are stored as (height, width, in, out), the layout TensorFlow.js
takes; everything else as PyTorch has it. The files are `<name>-<i>.bin`, or
with `--base64` `<name>-<i>.txt` holding the same bytes as base64 text: a
published Claude artifact serves text files but no binary ones.
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.backbone import UNetBackbone

HEIGHT, WIDTH, IN_CHANNELS = 288, 512, 9
# Name in the page and the manifest -> width of the first level. 64 is V2.
VARIANTS = {"w16": 16, "w32": 32, "v2": 64}
# The reference output is the model's output at every REFERENCE_STRIDE-th
# pixel, starting half a stride in.
REFERENCE_STRIDE = 16
# As base64 text 16 MiB, half of the 32 MiB a published page allows per file.
CHUNK_BYTES = 12 * 1024 * 1024


def fixed_input(height: int, width: int, channels: int) -> np.ndarray:
    """The fixed input, as (1, channels, height, width) float32 in [0, 1].

    `fixedInput` in static/pack_math.js computes the same values: keep the two
    in step.
    """
    c, y, x = np.meshgrid(
        np.arange(channels), np.arange(height), np.arange(width), indexing="ij"
    )
    values = ((x * 7 + y * 13 + c * 29) % 256) / 255
    return values.astype(np.float32)[None]


def random_model(base_channels: int, seed: int) -> UNetBackbone:
    """A model with every parameter random, the GroupNorm scales and shifts
    and the head's bias included: at their initial 1 and 0 the reference would
    not notice a page that ignored them."""
    torch.manual_seed(seed)
    model = UNetBackbone(in_channels=IN_CHANNELS, base_channels=base_channels)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.GroupNorm):
                module.weight.uniform_(0.5, 1.5)
                module.bias.uniform_(-0.5, 0.5)
        assert model.head.bias is not None
        model.head.bias.uniform_(-0.5, 0.5)
    return model.eval()


def pack_tensors(model: UNetBackbone) -> tuple[list[dict], bytes]:
    """The model's parameters as `[{name, shape, offset}]`, offsets in
    float32 values, and the bytes they point into."""
    tensors, parts, offset = [], [], 0
    for name, parameter in model.state_dict().items():
        array = parameter.numpy()
        if array.ndim == 4:
            array = array.transpose(2, 3, 1, 0)  # (out, in, h, w) -> (h, w, in, out)
        tensors.append({"name": name, "shape": list(array.shape), "offset": offset})
        parts.append(np.ascontiguousarray(array, dtype="<f4").tobytes())
        offset += array.size
    return tensors, b"".join(parts)


@torch.no_grad()
def reference_output(
    model: UNetBackbone, height: int, width: int, stride: int = REFERENCE_STRIDE
) -> list[float]:
    """The heatmaps for `fixed_input` at every `stride`-th pixel, flattened in
    (row, column, heatmap) order, which is the order TensorFlow.js stores its
    output in."""
    frames = torch.from_numpy(fixed_input(height, width, IN_CHANNELS))
    heatmaps = model(frames)[0]  # (heatmap, row, column)
    start = stride // 2
    sampled = heatmaps[:, start::stride, start::stride].permute(1, 2, 0)
    return [round(value, 6) for value in sampled.flatten().tolist()]


def conv_macs(model: UNetBackbone, height: int, width: int) -> int:
    """Multiply-accumulates of the model's convolutions on one input."""
    total = 0

    def count(module: nn.Module, _inputs: object, output: torch.Tensor) -> None:
        nonlocal total
        assert isinstance(module, nn.Conv2d)
        total += module.weight.numel() * output.shape[2] * output.shape[3]

    hooks = [
        module.register_forward_hook(count)
        for module in model.modules()
        if isinstance(module, nn.Conv2d)
    ]
    try:
        with torch.no_grad():
            model(torch.zeros(1, IN_CHANNELS, height, width))
    finally:
        for hook in hooks:
            hook.remove()
    return total


def write_pack(
    out_dir: Path,
    variants: dict[str, int] = VARIANTS,
    height: int = HEIGHT,
    width: int = WIDTH,
    seed: int = 0,
    chunk_bytes: int = CHUNK_BYTES,
    base64_text: bool = False,
) -> dict:
    """Write the weight files and `manifest.json` into `out_dir`; return the
    manifest. With `base64_text` each weight file is base64 text (`.txt`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "input": {"height": height, "width": width, "channels": IN_CHANNELS},
        "reference_stride": REFERENCE_STRIDE,
        "variants": [],
    }
    for name, base_channels in variants.items():
        model = random_model(base_channels, seed)
        tensors, data = pack_tensors(model)
        files = []
        for index, start in enumerate(range(0, len(data), chunk_bytes)):
            chunk = data[start : start + chunk_bytes]
            file_name = f"{name}-{index}.{'txt' if base64_text else 'bin'}"
            (out_dir / file_name).write_bytes(
                base64.b64encode(chunk) if base64_text else chunk
            )
            files.append(file_name)
        manifest["variants"].append(
            {
                "name": name,
                "base_channels": base_channels,
                "macs": conv_macs(model, height, width),
                "bytes": len(data),
                "files": files,
                "tensors": tensors,
                "reference": reference_output(model, height, width),
            }
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="directory to write")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--base64",
        action="store_true",
        help="write the weight files as base64 text, for a published Claude artifact",
    )
    args = parser.parse_args(argv)
    manifest = write_pack(args.out, seed=args.seed, base64_text=args.base64)
    for variant in manifest["variants"]:
        print(
            f"{variant['name']}: {variant['bytes'] / 1e6:.1f} MB in "
            f"{len(variant['files'])} files, {variant['macs'] / 1e9:.1f} GMACs",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
