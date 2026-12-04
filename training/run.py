from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader

from data import (
    Clip,
    Compose,
    FrameColorJitter,
    HorizontalFlip,
    Label,
    TrackNetDataset,
    build_dataset,
    discover_clips,
    source_to_model,
    split_clips,
    visibility_counts,
)
from models import WBCEFocalLoss, build_model, load_model
from training.evaluate import OUTCOMES, evaluate_epoch
from training.trainer import Trainer, experiment_dir

logger = logging.getLogger(__name__)

EVAL_STRIDE = 3
DISTANCE_PX = 4.0
HELD_OUT_SPLIT = "test"
HELD_OUT_GAMES = ("game8", "game9", "game10")
HELD_OUT_PART = "Test"


class HeldOutSplitError(ValueError):
    """The held-out split was asked for without ``final``."""


def require_final(split: str, final: bool) -> None:
    """Refuse the held-out test split unless ``final`` is set.

    Every entry point that can read a split calls this before it loads
    anything. ``final`` (``--final`` on the command line) is the owner's
    decision that the model is final.

    Raises:
        HeldOutSplitError: If ``split`` is the test split and ``final`` is false.
    """
    if split == HELD_OUT_SPLIT and not final:
        raise HeldOutSplitError(
            f"the {split} split is held out until the model is final: use "
            "--split val, or pass --final once the owner has decided the model "
            "is final"
        )


def require_final_for_path(path: str | Path, final: bool) -> None:
    """Refuse a path into the held-out test data unless ``final`` is set.

    The held-out data is any ``tennis/<game in HELD_OUT_GAMES>`` or
    ``badminton/<HELD_OUT_PART>`` in the resolved path, wherever it lies.

    Raises:
        HeldOutSplitError: If ``path`` lies in held-out data and ``final`` is
            false.
    """
    parts = Path(path).resolve().parts
    held_out = any(
        (sport == "tennis" and part in HELD_OUT_GAMES)
        or (sport == "badminton" and part == HELD_OUT_PART)
        for sport, part in zip(parts, parts[1:])
    )
    if held_out and not final:
        raise HeldOutSplitError(
            f"{path} is held-out test data, which stays unread until the model is "
            "final: use a train or val video, or pass --final once the owner has "
            "decided the model is final"
        )


def is_held_out_group(group: str) -> bool:
    return group in HELD_OUT_GAMES or group.split("/", 1)[0] == HELD_OUT_PART


def require_held_out_in_test(
    splits: dict[str, list[Clip]], built: Sequence[str], final: bool
) -> None:
    """Refuse held-out groups in a train or val split being built, unless ``final``.

    ``split_clips`` puts every group the config does not name in train, so a
    config that leaves a held-out game out of ``data.test_groups`` (or names
    it in ``data.val_groups``) would train or validate on it.

    Raises:
        HeldOutSplitError: If a split in ``built`` other than test holds a
            group ``is_held_out_group`` names and ``final`` is false.
    """
    if final:
        return
    for split in built:
        if split == HELD_OUT_SPLIT:
            continue
        leaked = sorted({c.group for c in splits[split] if is_held_out_group(c.group)})
        if leaked:
            raise HeldOutSplitError(
                f"the {split} split holds held-out test data ({', '.join(leaked)}), "
                "which stays unread until the model is final: name it in "
                "data.test_groups, or pass --final (evaluate, check-data) once the "
                "owner has decided the model is final"
            )


def load_config(path: str | Path) -> dict:
    """The YAML config at ``path``, merged over its base config if it names one.

    A top-level ``base: <path>``, relative to the directory of the file that
    names it, loads that config first, by the same rules, and merges this
    file's keys over it: a dict value merges key by key into the base's dict,
    any other value replaces the base's. The result has no ``base`` key.

    Raises:
        ValueError: If following the ``base`` keys leads back to a file
            already on the chain.
    """
    return _load_config(Path(path), ())


def _load_config(path: Path, chain: tuple[Path, ...]) -> dict:
    with open(path) as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict) or "base" not in config:
        return config
    chain = (*chain, path.resolve())
    base_path = path.parent / config.pop("base")
    if base_path.resolve() in chain:
        names = " -> ".join(str(p) for p in (*chain, base_path.resolve()))
        raise ValueError(f"config base chain forms a cycle: {names}")
    return _merge(_load_config(base_path, chain), config)


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _build_datasets(
    config: dict, splits: Sequence[str], skip_empty: bool = False, final: bool = False
) -> dict[str, ConcatDataset]:
    data = config["data"]
    clips = split_clips(discover_clips(data), data["val_groups"], data["test_groups"])
    require_held_out_in_test(clips, splits, final)
    width, height = config["input_size"]
    datasets = {}
    for split in splits:
        if not clips[split]:
            if skip_empty:
                logger.info("%s: no clips, skipped", split)
                continue
            raise ValueError(
                f"the {split} split has no clips: name at least one group in "
                f"data.{split}_groups"
            )
        if split == "train":
            stride = config["train_stride"]
            flip = [HorizontalFlip()] if config["horizontal_flip"] else []
            settings = config["color_jitter"]
            jitter = FrameColorJitter(
                brightness=settings["brightness"],
                contrast=settings["contrast"],
                saturation=settings["saturation"],
                p=settings["p"],
            )
            transform = Compose([*flip, jitter])
        else:
            stride, transform = EVAL_STRIDE, None
        datasets[split] = build_dataset(
            clips[split],
            stride=stride,
            radius=config["heatmap_radius"],
            height=height,
            width=width,
            transform=transform,
            background=config["background_frame"],
        )
        logger.info(
            "%s: %d clips, %d windows", split, len(clips[split]), len(datasets[split])
        )
    return datasets


def run_training(config: dict, resume: str | Path | None = None) -> None:
    """Train ``build_model(config)`` on the train split, validating on the val split.

    ``config`` must hold only plain YAML types: the trainer stores it in every
    checkpoint. With ``resume``, training continues from that checkpoint.

    Raises:
        FileNotFoundError: If ``resume`` is given but does not exist.
        IsADirectoryError: If ``resume`` is given but is a directory.
        FileExistsError: If this experiment already has a ``latest.pt`` and
            ``resume`` is not that same file (paths compared after resolving
            symlinks): a fresh run, or one resumed from another checkpoint,
            would overwrite it. This includes another checkpoint of this
            experiment, such as its ``best.pt``.
        All are checked before anything is built or written.
        HeldOutSplitError: If the config puts held-out test data in train or
            val (see ``require_held_out_in_test``), before any clip is read.
    """
    if resume is not None and not Path(resume).is_file():
        if Path(resume).is_dir():
            raise IsADirectoryError(
                f"resume checkpoint {resume} is a directory, not a checkpoint file"
            )
        raise FileNotFoundError(f"resume checkpoint {resume} does not exist")
    latest = Path(experiment_dir(config, "checkpoint_dir")) / "latest.pt"
    if latest.exists():
        if resume is None:
            raise FileExistsError(
                f"{latest} already exists and a fresh run would overwrite it: "
                f"pass --resume {latest} to continue that run, or set a different "
                "experiment_name to start a new one"
            )
        source, target = Path(resume).resolve(), latest.resolve()
        if source != target:
            if source.parent == target.parent:
                raise FileExistsError(
                    f"continuing from {resume} would replace this run's own "
                    f"{latest}: set a new experiment_name to branch a new run from it"
                )
            raise FileExistsError(
                f"{latest} already exists and resuming from {resume} would "
                "overwrite it: use the config whose experiment_name matches that "
                "checkpoint to continue its run, or set a new experiment_name to "
                "start a new run from it"
            )
    datasets = _build_datasets(config, ("train", "val"))
    model = _build_seeded_model(config)
    trainer = Trainer(
        model, WBCEFocalLoss(), datasets["train"], datasets["val"], config
    )
    if resume is not None:
        _warn_config_changes(trainer.load_checkpoint(str(resume)), config)
        logger.info("Resumed from %s at step %d", resume, trainer.global_step)
    trainer.train()


def _build_seeded_model(config: dict) -> torch.nn.Module:
    torch.manual_seed(config["seed"])
    return build_model(config)


_RUN_LENGTH_KEYS = ("epochs", "max_steps")
_RESTORED_KEYS = ("optimizer", "learning_rate", "weight_decay", "lr_schedule")
_VALUE_BEFORE_KEY: dict[str, object] = {
    "horizontal_flip": True,
    "background_frame": False,
    "color_jitter": {"brightness": 0.3, "contrast": 0.3, "saturation": 0.3, "p": 1.0},
    "mixup_alpha": 0.0,
}


def _warn_config_changes(stored: dict, current: dict) -> None:
    def before(key: str) -> object:
        return stored[key] if key in stored else _VALUE_BEFORE_KEY.get(key)

    changes = [
        f"{key}: {before(key)!r} -> {current.get(key)!r}"
        for key in sorted(stored.keys() | current.keys())
        if key not in _RUN_LENGTH_KEYS and before(key) != current.get(key)
    ]
    if not changes:
        return
    message = "Resuming with a config that differs from the checkpoint's: " + "; ".join(
        changes
    )
    restored = [key for key in _RESTORED_KEYS if before(key) != current.get(key)]
    if restored:
        message += (
            ". The optimizer and LR schedule are restored from the checkpoint, "
            "so these changes have no effect: " + ", ".join(restored)
        )
    logger.warning(message)


def _source_res_distance(dataset: ConcatDataset, width: int, height: int) -> float:
    sizes = {cast(TrackNetDataset, d).source_size for d in dataset.datasets}
    if len(sizes) != 1:
        raise ValueError(f"clips in the split differ in source size: {sorted(sizes)}")
    ((source_width, source_height),) = sizes
    if width * source_height != height * source_width:
        raise ValueError(
            f"resizing {source_width}x{source_height} frames to {width}x{height} "
            "changes the aspect ratio, so no single source-pixel distance applies"
        )
    return DISTANCE_PX * width / source_width


def checkpoint_background(
    config: dict, stored: dict | None, weights: str | Path
) -> bool:
    """Whether to give the model at ``weights`` a background frame.

    ``stored`` is the config ``load_model`` returned for ``weights``. For a
    trainer checkpoint its ``background_frame`` decides (false if the key is
    absent: the checkpoint predates it), with a warning if ``config`` says
    otherwise. A bare state dict (``stored`` None) has no training config;
    ``load_model`` builds it as the default 9-channel model, so the answer is
    false, with a warning if ``config`` says true.
    """
    configured = config["background_frame"]
    if stored is None:
        if configured:
            logger.warning(
                "%s is a bare state dict, loaded as the 9-channel model; the "
                "config says background_frame=True. Using no background frame.",
                weights,
            )
        return False
    trained = bool(stored.get("background_frame", False))
    if trained != configured:
        logger.warning(
            "%s was trained with background_frame=%s; the config says %s. "
            "Using the checkpoint's value.",
            weights,
            trained,
            configured,
        )
    return trained


def run_evaluation(
    config: dict, weights: str | Path, split: str, final: bool = False
) -> dict:
    """Evaluate ``weights`` on the "val" or "test" split under two protocols.

    The test split needs ``final`` (see ``require_final``).

    Both count a detection within 4 px of the label as a true positive:
    ``model_res_4px`` measures in heatmap pixels at model resolution,
    ``source_res_4px`` in pixels of the source video.

    The model is built as ``weights`` was trained (see ``load_model``), and
    the checkpoint's ``background_frame`` overrides the config's (see
    ``checkpoint_background``).

    Returns:
        {"split", "frames": frames scored, "model_res_4px": metrics,
        "source_res_4px": metrics}, each metrics dict as ``evaluate_epoch``
        returns it.

    Raises:
        HeldOutSplitError: As ``require_final`` raises it, before anything is
            loaded.
        ValueError: If the split's clips differ in source size or the resize
            to ``input_size`` changes their aspect ratio.
    """
    require_final(split, final)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stored = load_model(weights, device)
    background = checkpoint_background(config, stored, weights)
    datasets = _build_datasets(
        config | {"background_frame": background}, (split,), final=final
    )
    dataset = datasets[split]
    width, height = config["input_size"]
    distances = {
        "model_res_4px": DISTANCE_PX,
        "source_res_4px": _source_res_distance(dataset, width, height),
    }
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
    )

    metrics = {
        protocol: evaluate_epoch(
            model,
            loader,
            device,
            detection_threshold=config["detection_threshold"],
            distance_threshold=distance,
        )
        for protocol, distance in distances.items()
    }
    frames = sum(metrics["model_res_4px"][outcome] for outcome in OUTCOMES)
    return {"split": split, "frames": frames, **metrics}


SPLITS = ("train", "val", "test")
MARKER_BGR = (255, 0, 255)
MARKER_RADIUS = 6
CROP_SIZE = 64
CROP_ZOOM = 4


def write_label_overlays(
    config: dict, out_dir: str | Path, count: int = 12, final: bool = False
) -> list[Path]:
    """Write PNGs of visible-ball labels drawn on their frames, for a human to check.

    Covers the train and val splits, and the test split too only with
    ``final`` (see ``require_final``); without it the test split is never built.
    The datasets are built as for training, so a clip that would break training
    raises here with the same error. The one exception: no background frame is
    computed, so a frame that only the background would fail to read is not
    caught. ``count`` visible-ball frames are shared out across the splits in
    turn (each split gets one before any gets two) and evenly spaced within
    each split; if the splits hold fewer, all of them are written. Each PNG
    shows the frame at model resolution with a hollow circle at the rescaled
    label, beside a 4x enlargement of the 64x64 region centred on the label.
    Files are named ``<split>_<group>_<clip>_<frame>.png``, with any ``/`` in
    the group (a badminton ``<part>/<match>``) written as ``-``.

    Logs, per split, the clip count, the frame count, how many label rows
    hold each raw visibility value, how many visible labels lie outside
    the source frame, how many clips have non-consecutive frame ids (with a
    warning for each) and the distinct source frame sizes. A split with no
    clips is skipped with a log line.

    Returns:
        The written paths: train first, then val, then test (with ``final``),
        each in clip and frame order.
    """
    candidates: dict[str, list[tuple[TrackNetDataset, int]]] = {}
    splits = SPLITS
    if not final:
        splits = tuple(s for s in SPLITS if s != HELD_OUT_SPLIT)
        logger.info(
            "%s: held out until the model is final, skipped (--final includes it)",
            HELD_OUT_SPLIT,
        )
    datasets = _build_datasets(
        config | {"background_frame": False}, splits, skip_empty=True, final=final
    )
    for split, dataset in datasets.items():
        clips = [cast(TrackNetDataset, d) for d in dataset.datasets]
        visibility: Counter[int] = Counter()
        for clip in clips:
            visibility.update(visibility_counts(clip.label_path))
        gapped = 0
        for clip in clips:
            gap = _first_frame_gap(clip)
            if gap is not None:
                gapped += 1
                logger.warning(
                    "%s: frame ids are not consecutive: they jump from %d to %d",
                    clip.frames_dir,
                    *gap,
                )
        logger.info(
            "%s: %d clips, %d frames, visibility %s, "
            "%d visible labels outside the frame, "
            "%d clips with non-consecutive frame ids, source sizes %s",
            split,
            len(clips),
            sum(clip.num_frames for clip in clips),
            dict(sorted(visibility.items())),
            sum(_outside_frame(clip, label) for clip in clips for label in clip.labels),
            gapped,
            ", ".join(f"{w}x{h}" for w, h in sorted({c.source_size for c in clips})),
        )
        candidates[split] = [
            (clip, i)
            for clip in clips
            for i, label in enumerate(clip.labels)
            if label.visible
        ]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shares = _round_robin_shares(count, {s: len(c) for s, c in candidates.items()})
    paths = []
    for split, n in shares.items():
        frames = candidates[split]
        for k in range(n):
            clip, i = frames[(2 * k + 1) * len(frames) // (2 * n)]
            group = clip.group.replace("/", "-")
            stem = clip.frame_paths[i].stem
            path = out_dir / f"{split}_{group}_{clip.frames_dir.name}_{stem}.png"
            if not cv2.imwrite(str(path), _label_overlay(clip, i)):
                raise OSError(f"failed to write {path}")
            paths.append(path)
    if len(paths) < count:
        logger.warning(
            "only %d visible-ball frames in the dataset, fewer than the %d asked for",
            len(paths),
            count,
        )
    return paths


def _round_robin_shares(total: int, capacities: dict[str, int]) -> dict[str, int]:
    shares = dict.fromkeys(capacities, 0)
    while total > 0 and any(shares[k] < capacities[k] for k in shares):
        for key in shares:
            if total > 0 and shares[key] < capacities[key]:
                shares[key] += 1
                total -= 1
    return shares


def _first_frame_gap(clip: TrackNetDataset) -> tuple[int, int] | None:
    frames = [label.frame for label in clip.labels]
    return next(((a, b) for a, b in pairwise(frames) if b - a > 1), None)


def _outside_frame(clip: TrackNetDataset, label: Label) -> bool:
    source_width, source_height = clip.source_size
    return label.visible and not (
        0 <= label.x < source_width and 0 <= label.y < source_height
    )


def _label_overlay(clip: TrackNetDataset, i: int) -> np.ndarray:
    width, height = clip.width, clip.height
    source_width, source_height = clip.source_size
    label = clip.labels[i]
    if _outside_frame(clip, label):
        logger.warning(
            "%s: label of frame %d at (%s, %s) lies outside the %dx%d frame",
            clip.label_path,
            label.frame,
            label.x,
            label.y,
            source_width,
            source_height,
        )
    x = source_to_model(label.x, source_width, width)
    y = source_to_model(label.y, source_height, height)
    cx, cy = round(x), round(y)
    ox, oy = min(max(cx, 0), width), min(max(cy, 0), height)

    image = cv2.imread(str(clip.frame_paths[i]))
    if image is None:
        raise RuntimeError(f"Failed to read image: {clip.frame_paths[i]}")
    frame = cv2.resize(image, (width, height))

    half = CROP_SIZE // 2
    padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
    crop = padded[oy : oy + CROP_SIZE, ox : ox + CROP_SIZE]
    enlarged = cv2.resize(
        crop, None, fx=CROP_ZOOM, fy=CROP_ZOOM, interpolation=cv2.INTER_NEAREST
    )
    centre = (
        _pixel_centre_after_nearest_zoom(x - ox + half, CROP_ZOOM),
        _pixel_centre_after_nearest_zoom(y - oy + half, CROP_ZOOM),
    )
    cv2.circle(enlarged, centre, MARKER_RADIUS * CROP_ZOOM, MARKER_BGR, 1)
    cv2.circle(frame, (cx, cy), MARKER_RADIUS, MARKER_BGR, 1)

    side = CROP_SIZE * CROP_ZOOM
    canvas = np.zeros((max(height, side), width + side, 3), dtype=np.uint8)
    canvas[:height, :width] = frame
    canvas[:side, width:] = enlarged
    return canvas


def _pixel_centre_after_nearest_zoom(coord: float, zoom: int) -> int:
    return round(coord * zoom + (zoom - 1) / 2)
