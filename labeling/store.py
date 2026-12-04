from __future__ import annotations

import csv
import io
import json
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType

from labeling.files import sibling, write_atomically
from labeling.frames import record_differences

HEADER = ["Frame", "Visibility", "X", "Y"]


class Visibility(IntEnum):
    NO_BALL = 0
    VISIBLE = 1
    HARD_TO_SEE = 2
    CANNOT_TELL = 3


WITH_POSITION = (Visibility.VISIBLE, Visibility.HARD_TO_SEE)

type CentredSourcePixel = float


@dataclass(frozen=True)
class HandLabel:
    visibility: int
    x: CentredSourcePixel | None
    y: CentredSourcePixel | None


def check_frame(frame: int, num_frames: int) -> None:
    if not 0 <= frame < num_frames:
        raise ValueError(f"frame {frame} is outside 0-{num_frames - 1}")


def check_label(
    frame: int, label: HandLabel, num_frames: int, width: int, height: int
) -> HandLabel:
    """``label`` with its coordinates rounded to two decimals, or ValueError.
    Checks the types too."""
    check_frame(frame, num_frames)
    vis = label.visibility
    if type(vis) is not int or vis not in Visibility:
        raise ValueError(f"visibility must be 0, 1, 2 or 3, got {vis!r}")
    if vis not in WITH_POSITION:
        if label.x is not None or label.y is not None:
            raise ValueError(f"visibility {vis} takes no coordinates")
        return label
    coords = []
    for name, value, size in (("x", label.x, width), ("y", label.y, height)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (isinstance(value, float) and not math.isfinite(value))
            or not 0 <= value <= size - 1
        ):
            raise ValueError(
                f"visibility {vis} needs {name} in 0-{size - 1}, got {value!r}"
            )
        coords.append(round(value, 2))
    return HandLabel(vis, *coords)


def check_source(path: Path, source: Mapping[str, object]) -> None:
    """Refuse the existing CSV ``path`` unless its ``.source.json`` holds the
    source record ``source``, compared on the keys of ``source`` only."""
    record = sibling(path, ".source.json")
    fix = "pass another --out, or the frames it was made on"
    try:
        then = json.loads(record.read_text())
    except FileNotFoundError:
        raise ValueError(
            f"{path} has no {record.name}, so which frames it labels is unknown: {fix}"
        ) from None
    except ValueError as e:
        raise ValueError(f"{record} is not JSON ({e}): {fix}") from None
    if not isinstance(then, dict):
        raise ValueError(f"{record} does not hold a JSON object: {fix}")
    if differences := record_differences({k: then.get(k) for k in source}, source):
        raise ValueError(
            f"{path} labels other frames ({'; '.join(differences)}): {fix}"
        )


class LabelStore:
    """The labels of a clip of ``num_frames`` frames of ``width`` x ``height``,
    whose frames are described by the source record ``source``.

    A new CSV is created holding the header only, after ``<path>.source.json``
    holding ``source``. An existing CSV is loaded (any problem in it raised as
    a ValueError naming the line) only if its ``.source.json`` matches
    ``source``. Changes from several threads are made one at a time, and none
    after ``close``.
    """

    _labels: dict[int, HandLabel]

    def __init__(
        self,
        path: str | Path,
        num_frames: int,
        width: int,
        height: int,
        source: Mapping[str, object],
    ):
        self.path = Path(path)
        self.num_frames, self.width, self.height = num_frames, width, height
        self._lock = threading.Lock()
        self._closed = False
        if self.path.exists():
            check_source(self.path, source)
            self._labels = self._load()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_atomically(
                sibling(self.path, ".source.json"), json.dumps(source, indent=1) + "\n"
            )
            self._write({})

    @property
    def labels(self) -> Mapping[int, HandLabel]:
        return MappingProxyType(self._labels)

    def set(self, frame: int, label: HandLabel) -> HandLabel:
        label = self._check(frame, label)
        with self._lock:
            self._require_open()
            self._write({**self._labels, frame: label})
        return label

    def delete(self, frame: int) -> None:
        check_frame(frame, self.num_frames)
        with self._lock:
            self._require_open()
            if frame in self._labels:
                self._write({k: v for k, v in self._labels.items() if k != frame})

    def close(self) -> None:
        """Wait for a change being written, then refuse any other."""
        with self._lock:
            self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise OSError("the label tool is stopping")

    def _check(self, frame: int, label: HandLabel) -> HandLabel:
        return check_label(frame, label, self.num_frames, self.width, self.height)

    def _write(self, labels: dict[int, HandLabel]) -> None:
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(HEADER)
        for frame, label in sorted(labels.items()):
            x, y = label.x, label.y
            xy = ["", ""] if x is None or y is None else [f"{x:.2f}", f"{y:.2f}"]
            writer.writerow([frame, label.visibility, *xy])
        write_atomically(self.path, text.getvalue())
        self._labels = labels

    def _load(self) -> dict[int, HandLabel]:
        labels: dict[int, HandLabel] = {}
        with open(self.path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header != HEADER:
                raise ValueError(
                    f"{self.path}, line 1: header {header!r}, expected {HEADER!r}"
                )
            for row in reader:
                try:
                    if len(row) != 4:
                        raise ValueError(f"{len(row)} fields, expected 4")
                    frame, vis = int(row[0]), int(row[1])
                    x, y = (float(v) if v else None for v in row[2:])
                    if frame in labels:
                        raise ValueError(f"duplicate frame {frame}")
                    labels[frame] = self._check(frame, HandLabel(vis, x, y))
                except ValueError as e:
                    raise ValueError(
                        f"{self.path}, line {reader.line_num}: {e}"
                    ) from None
        return labels
