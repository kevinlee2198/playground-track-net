"""The browser speed test: weight packs (speedtest/pack.py) and, through Node,
the page's pure functions, its network's numbers against PyTorch's, and its
script in a stubbed browser (speedtest/static/)."""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from models.backbone import UNetBackbone
from speedtest import pack

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "speedtest" / "static"
JS_TESTS = REPO / "tests" / "js" / "speedtest_test.js"
PAGE_TESTS = REPO / "tests" / "js" / "speedtest_page_test.js"

# Small enough to be quick, and the height and width differ and are not
# multiples of the reference stride's double, so a swapped axis shows.
HEIGHT, WIDTH = 48, 80
SMALL = {"t8": 8, "t16": 16}


@pytest.fixture(scope="module")
def small_pack(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("pack")
    # 100,000 bytes cuts t8 (about 640 KB) in seven and t16 in 26.
    manifest = pack.write_pack(
        out, variants=SMALL, height=HEIGHT, width=WIDTH, chunk_bytes=100_000
    )
    return out, manifest


class TestBaseChannels:
    def test_default_is_v2(self):
        shapes = {k: tuple(v.shape) for k, v in UNetBackbone().state_dict().items()}
        assert shapes["down1.conv1.conv.weight"] == (64, 9, 3, 3)
        assert shapes["bottleneck.conv3.conv.weight"] == (512, 512, 3, 3)
        assert shapes["up1.conv1.conv.weight"] == (256, 768, 3, 3)
        assert shapes["up3.conv1.conv.weight"] == (64, 192, 3, 3)
        assert shapes["head.weight"] == (3, 64, 1, 1)

    def test_narrower_model_halves_every_width(self):
        wide = UNetBackbone().state_dict()
        narrow = UNetBackbone(base_channels=32).state_dict()
        assert wide.keys() == narrow.keys()
        for name, tensor in narrow.items():
            # Every channel count halves; kernel sides and the 3 heatmaps stay.
            expected = [side // 2 if side > 3 else side for side in wide[name].shape]
            if name == "down1.conv1.conv.weight":
                expected[1] = 9  # the input still has 9 channels
            assert list(tensor.shape) == expected, name

    def test_narrower_model_runs(self):
        model = UNetBackbone(base_channels=8).eval()
        with torch.no_grad():
            out = model(torch.rand(1, 9, HEIGHT, WIDTH))
        assert out.shape == (1, 3, HEIGHT, WIDTH)
        assert 0 <= out.min() and out.max() <= 1


class TestInput:
    def test_shape_type_and_range(self):
        frames = pack.fixed_input(6, 10, 9)
        assert frames.shape == (1, 9, 6, 10)
        assert frames.dtype == np.float32
        assert frames.min() == 0 and frames.max() <= 1

    def test_values_follow_the_formula(self):
        frames = pack.fixed_input(HEIGHT, WIDTH, 9)
        for c, y, x in [(0, 0, 0), (8, 0, 0), (0, 47, 0), (0, 0, 79), (5, 31, 62)]:
            expected = np.float32(((x * 7 + y * 13 + c * 29) % 256) / 255)
            assert frames[0, c, y, x] == expected, (c, y, x)

    def test_every_channel_and_row_differs(self):
        frames = pack.fixed_input(HEIGHT, WIDTH, 9)[0]
        assert len({channel.tobytes() for channel in frames}) == 9
        assert not np.array_equal(frames[0, 0], frames[0, 1])


class TestRandomModel:
    def test_same_seed_same_weights(self):
        a, b = pack.random_model(8, seed=3), pack.random_model(8, seed=3)
        for name, tensor in a.state_dict().items():
            assert torch.equal(tensor, b.state_dict()[name]), name

    def test_other_seed_other_weights(self):
        a, b = pack.random_model(8, seed=3), pack.random_model(8, seed=4)
        assert not torch.equal(a.head.weight, b.head.weight)

    def test_no_parameter_is_left_at_its_initial_constant(self):
        """A page that dropped a scale, a shift or the head's bias must change
        the output, so none of them may be all ones or all zeros."""
        model = pack.random_model(8, seed=0)
        for name, tensor in model.state_dict().items():
            assert tensor.unique().numel() > 1, name
        assert not model.training


class TestPackTensors:
    def test_layout(self):
        model = pack.random_model(8, seed=0)
        tensors, data = pack.pack_tensors(model)
        state = model.state_dict()
        assert [t["name"] for t in tensors] == list(state)
        values = np.frombuffer(data, dtype="<f4")
        offset = 0
        for entry in tensors:
            assert entry["offset"] == offset, entry["name"]
            stored = values[offset : offset + int(np.prod(entry["shape"]))]
            original = state[entry["name"]].numpy()
            if original.ndim == 4:
                out_channels, in_channels, rows, columns = original.shape
                assert entry["shape"] == [rows, columns, in_channels, out_channels]
                restored = stored.reshape(entry["shape"]).transpose(3, 2, 0, 1)
            else:
                assert entry["shape"] == list(original.shape)
                restored = stored.reshape(entry["shape"])
            assert np.array_equal(restored, original), entry["name"]
            offset += stored.size
        assert offset == values.size


class TestReference:
    def test_values_are_the_models_output_on_the_sampling_grid(self):
        model = pack.random_model(8, seed=0)
        reference = pack.reference_output(model, HEIGHT, WIDTH, stride=16)
        with torch.no_grad():
            heatmaps = model(torch.from_numpy(pack.fixed_input(HEIGHT, WIDTH, 9)))[0]
        rows, columns = range(8, HEIGHT, 16), range(8, WIDTH, 16)
        assert len(reference) == len(rows) * len(columns) * 3
        i = 0
        for y in rows:
            for x in columns:
                for k in range(3):
                    assert reference[i] == pytest.approx(
                        heatmaps[k, y, x].item(), abs=1e-6
                    )
                    i += 1

    def test_the_reference_is_not_flat(self):
        """A reference near one value everywhere would pass a wrong network."""
        reference = pack.reference_output(pack.random_model(8, seed=0), HEIGHT, WIDTH)
        assert max(reference) - min(reference) > 0.1


class TestConvMacs:
    def test_counts_every_convolution(self):
        # One level at full size, by hand, for base width 8 on a 16x16 input:
        # kernel values times output pixels, per convolution.
        full, half, quarter, eighth = 16 * 16, 8 * 8, 4 * 4, 2 * 2
        expected = (
            (9 * 8 * 9 + 8 * 8 * 9) * full  # down1
            + (8 * 16 * 9 + 16 * 16 * 9) * half  # down2
            + (16 * 32 * 9 + 32 * 32 * 9) * quarter  # down3
            + (32 * 64 * 9 + 2 * 64 * 64 * 9) * eighth  # bottleneck
            + (96 * 32 * 9 + 32 * 32 * 9) * quarter  # up1
            + (48 * 16 * 9 + 16 * 16 * 9) * half  # up2
            + (24 * 8 * 9 + 8 * 8 * 9) * full  # up3
            + 8 * 3 * full  # head, 1x1
        )
        assert pack.conv_macs(UNetBackbone(base_channels=8), 16, 16) == expected

    def test_v2_costs_about_a_hundred_gmacs(self):
        macs = pack.conv_macs(UNetBackbone(), pack.HEIGHT, pack.WIDTH)
        assert macs == pytest.approx(101.4e9, rel=0.005)

    def test_leaves_no_hooks_behind(self):
        model = UNetBackbone(base_channels=8)
        pack.conv_macs(model, 16, 16)
        assert all(not m._forward_hooks for m in model.modules())


class TestWritePack:
    def test_files_and_manifest(self, small_pack: tuple[Path, dict]):
        out, manifest = small_pack
        assert json.loads((out / "manifest.json").read_text()) == manifest
        assert manifest["input"] == {"height": HEIGHT, "width": WIDTH, "channels": 9}
        assert manifest["reference_stride"] == pack.REFERENCE_STRIDE
        assert [v["name"] for v in manifest["variants"]] == list(SMALL)
        named = {"manifest.json"}
        for variant in manifest["variants"]:
            chunks = [(out / name).read_bytes() for name in variant["files"]]
            assert len(chunks) > 1
            assert all(len(chunk) == 100_000 for chunk in chunks[:-1])
            assert 0 < len(chunks[-1]) <= 100_000
            data = b"".join(chunks)
            assert len(data) == variant["bytes"]
            model = pack.random_model(variant["base_channels"], seed=0)
            assert data == pack.pack_tensors(model)[1]
            assert variant["tensors"] == pack.pack_tensors(model)[0]
            assert variant["macs"] == pack.conv_macs(model, HEIGHT, WIDTH)
            assert variant["reference"] == pack.reference_output(model, HEIGHT, WIDTH)
            named.update(variant["files"])
        assert {path.name for path in out.iterdir()} == named

    def test_base64_pack_holds_the_same_bytes_as_text(self, small_pack, tmp_path):
        out, manifest = small_pack
        text = pack.write_pack(
            tmp_path / "text",
            variants=SMALL,
            height=HEIGHT,
            width=WIDTH,
            chunk_bytes=100_000,
            base64_text=True,
        )
        for binary, encoded in zip(manifest["variants"], text["variants"], strict=True):
            assert encoded["files"] == [
                name.replace(".bin", ".txt") for name in binary["files"]
            ]
            for binary_name, text_name in zip(
                binary["files"], encoded["files"], strict=True
            ):
                content = (tmp_path / "text" / text_name).read_text(encoding="ascii")
                assert (
                    base64.b64decode(content, validate=True)
                    == (out / binary_name).read_bytes()
                )
            # Everything but the file names is the binary pack's.
            assert {**encoded, "files": binary["files"]} == binary

    def test_default_variants_are_v2_and_two_narrower(self):
        # In this order: the page runs them as listed and must start small.
        assert list(pack.VARIANTS.items()) == [("w16", 16), ("w32", 32), ("v2", 64)]
        assert (pack.HEIGHT, pack.WIDTH, pack.IN_CHANNELS) == (288, 512, 9)
        # A published page takes files of at most 32 MiB, and as base64 text a
        # weight file is a third larger than its bytes.
        assert pack.CHUNK_BYTES * 4 / 3 <= 32 * 1024 * 1024

    @pytest.mark.parametrize(
        ("flags", "base64_text"), [([], False), (["--base64"], True)]
    )
    def test_main_writes_the_default_pack(
        self, tmp_path, monkeypatch, capsys, flags, base64_text
    ):
        calls = []

        def fake_write_pack(out_dir: Path, seed: int, base64_text: bool) -> dict:
            calls.append((out_dir, seed, base64_text))
            return {
                "variants": [
                    {
                        "name": "v2",
                        "bytes": 40_600_000,
                        "files": ["a", "b"],
                        "macs": 101.4e9,
                    }
                ]
            }

        monkeypatch.setattr(pack, "write_pack", fake_write_pack)
        pack.main(["--out", str(tmp_path / "p"), "--seed", "5", *flags])
        assert calls == [(tmp_path / "p", 5, base64_text)]
        assert "v2: 40.6 MB in 2 files, 101.4 GMACs" in capsys.readouterr().err


# ---- The page's JavaScript, in Node ---------------------------------------


@pytest.fixture(scope="module")
def node() -> str:
    path = shutil.which("node")
    if path is None:
        pytest.skip("node is not installed: the page's JavaScript is not tested")
    return path


@pytest.fixture(scope="module")
def js_results(
    node: str, small_pack: tuple[Path, dict], tmp_path_factory: pytest.TempPathFactory
) -> dict:
    out, manifest = small_pack
    first = manifest["variants"][0]
    model = pack.random_model(first["base_channels"], seed=0)
    state = model.state_dict()
    with torch.no_grad():
        heatmaps = model(torch.from_numpy(pack.fixed_input(HEIGHT, WIDTH, 9)))[0]

    def kernel_sample(name: str, row: int, column: int, source: int, target: int):
        out_channels, in_channels, _, columns = state[name].shape
        index = (
            (row * columns + column) * in_channels + source
        ) * out_channels + target
        value = state[name][target, source, row, column].item()
        return {"name": name, "index": index, "value": value}

    fixture = {
        "input": {
            "height": 5,
            "width": 7,
            "channels": 9,
            # (channel, row, column) -> (row, column, channel)
            "values": pack.fixed_input(5, 7, 9)[0]
            .transpose(1, 2, 0)
            .flatten()
            .tolist(),
        },
        "samples": [
            kernel_sample("down1.conv1.conv.weight", 0, 2, 7, 5),
            kernel_sample("up1.conv1.conv.weight", 2, 1, 90, 30),
            kernel_sample("head.weight", 0, 0, 6, 2),
            {
                "name": "down2.conv1.norm.weight",
                "index": 11,
                "value": state["down2.conv1.norm.weight"][11].item(),
            },
            {"name": "head.bias", "index": 2, "value": state["head.bias"][2].item()},
        ],
        # (heatmap, row, column) -> (row, column, heatmap)
        "output": heatmaps.permute(1, 2, 0).flatten().tolist(),
    }
    path = tmp_path_factory.mktemp("js") / "fixture.json"
    path.write_text(json.dumps(fixture))
    done = subprocess.run(
        [node, str(JS_TESTS), str(STATIC), str(path), str(out)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(done.stdout)


def failures(results: dict) -> str:
    return "\n\n".join(f"{f['name']}:\n{f['message']}" for f in results["failed"])


def test_page_javascript(js_results: dict):
    """tests/js/speedtest_test.js: pack_math.js, and model.js run on a stand-in
    for TensorFlow.js that computes, against PyTorch's output."""
    assert not js_results["failed"], failures(js_results)
    assert len(js_results["passed"]) >= 13


def test_page_script_in_a_stubbed_browser(node: str):
    """tests/js/speedtest_page_test.js: bench.js with a fake clock, DOM,
    TensorFlow.js, network and store (see its cases for what each checks)."""
    done = subprocess.run(
        [node, str(PAGE_TESTS), str(STATIC)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    results = json.loads(done.stdout)
    assert not results["failed"], failures(results)
    assert len(results["passed"]) >= 48


def test_page_loads_its_scripts_in_order_with_pinned_libraries():
    page = (STATIC / "page.html").read_text()
    sources = [part.split('"')[0] for part in page.split('<script src="')[1:]]
    assert sources == [
        "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
        "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js",
        "pack_math.js",
        "model.js",
        "bench.js",
    ]
    assert page.count('integrity="sha384-') == 2
    # A published page must be a whole document, and one that hides what
    # bench.js marks `hidden`.
    assert page.startswith("<!DOCTYPE html>")
    assert page.rstrip().endswith("</html>")
    assert "[hidden] { display: none !important; }" in page
