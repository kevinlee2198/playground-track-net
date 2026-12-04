from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import cv2

from data.extract import TEMP_SUFFIX, frame_file_name
from inference.video_preprocess import _decode, _image_files, _read_image

JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 95]
MANIFEST = "source.json"
NUMBERED = re.compile(r"(.*?)([0-9]+)")


class VideoRecord(TypedDict):
    kind: Literal["video"]
    name: str
    bytes: int
    mtime_ns: int


class ExtractedVideoRecord(VideoRecord):
    frames: int


type FileNameAndSize = list[str | int]


class DirectoryRecord(TypedDict):
    kind: Literal["directory"]
    path: str
    count: int
    files: list[FileNameAndSize]


type SourceRecord = ExtractedVideoRecord | DirectoryRecord


@dataclass(frozen=True)
class FrameSet:
    paths: list[Path]
    width: int
    height: int
    source: SourceRecord


def prepare_frames(source: str | Path, frames_dir: str | Path | None) -> FrameSet:
    """The frames of ``source``: a directory's images in name order, or a video's
    frames, decoded in order into ``frames_dir`` (frame i is the i-th frame that
    decodes, never found by seeking).

    A directory whose image names are one prefix and a number (``0001.png``,
    ``frame_1.png``) must have the numbers ascending when sorted by name
    (``0001.png``, not ``1.png ... 10.png``).

    A video is decoded into ``<frames_dir>.partial`` and renamed into place when
    complete, with a manifest holding the video's source record. A finished
    ``frames_dir`` is reused; a leftover ``.partial`` is removed and redone. A
    ``frames_dir`` that holds anything else, or the frames of another video (or
    of this one before it changed), is an error and left as it is.
    """
    source = Path(source)
    record: SourceRecord
    if source.is_dir():
        if frames_dir is not None:
            raise ValueError("--frames-dir applies only to a video, not a directory")
        paths = _image_files(source)
        record = _directory_record(source, paths)
    else:
        if frames_dir is None:
            raise ValueError("a video needs a frames directory")
        frames_dir = Path(frames_dir)
        if not frames_dir.exists():
            _extract(source, frames_dir)
        paths, record = _finished_extraction(source, frames_dir)
    height, width = _read_image(paths[0]).shape[:2]
    return FrameSet(paths, width, height, record)


def record_before_decoding(source: str | Path) -> VideoRecord | DirectoryRecord:
    """As much of the source record of ``source`` as is known without decoding
    it, in a second: a directory's whole record, a video's without its frame
    count."""
    source = Path(source)
    if source.is_dir():
        return _directory_record(source, _image_files(source))
    return _video_record(source)


def record_differences(
    then: Mapping[str, object], now: Mapping[str, object]
) -> list[str]:
    """What differs between two source records, one phrase per key."""
    keys = ["kind"] if then.get("kind") != now.get("kind") else [*then, *now]
    differences = []
    for key in dict.fromkeys(keys):
        a, b = then.get(key), now.get(key)
        if a == b:
            continue
        if isinstance(a, list) and isinstance(b, list):
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            i = min(len(a), len(b)) if i is None else i
            a = a[i] if i < len(a) else "nothing"
            b = b[i] if i < len(b) else "nothing"
            key = f"{key}[{i}]"
        differences.append(f"{key} was {a!r}, is {b!r}")
    return differences


def _directory_record(directory: Path, paths: list[Path]) -> DirectoryRecord:
    _require_numeric_order(directory, paths)
    return {
        "kind": "directory",
        "path": str(directory.resolve()),
        "count": len(paths),
        "files": [[p.name, p.stat().st_size] for p in paths],
    }


def _require_numeric_order(directory: Path, paths: list[Path]) -> None:
    numbered = [m for p in paths if (m := NUMBERED.fullmatch(p.stem))]
    if len(numbered) < len(paths) or len({m[1] for m in numbered}) != 1:
        return
    numbers = [int(m[2]) for m in numbered]
    for i in range(1, len(paths)):
        if numbers[i] <= numbers[i - 1]:
            raise ValueError(
                f"the frames in {directory} are taken in name order, which puts "
                f"{paths[i - 1].name} before {paths[i].name}: zero-pad the numbers "
                "(0001.png, 0002.png, ...) so that name order is frame order"
            )


def _video_record(video: Path) -> VideoRecord:
    stat = video.stat()
    return {
        "kind": "video",
        "name": video.name,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _extract(video: Path, frames_dir: Path) -> None:
    record = _video_record(video)
    temp = frames_dir.with_name(frames_dir.name + TEMP_SUFFIX)
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    try:
        count = 0
        for image in _decode(video):
            path = temp / frame_file_name(count)
            if not cv2.imwrite(str(path), image, JPEG_PARAMS):
                raise OSError(f"failed to write {path}")
            count += 1
        if count == 0:
            raise ValueError(f"{video} decodes no frames")
        manifest = ExtractedVideoRecord(**record, frames=count)
        (temp / MANIFEST).write_text(json.dumps(manifest) + "\n")
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    temp.rename(frames_dir)
    print(f"Decoded {count} frames of {video} into {frames_dir}")


def _finished_extraction(
    video: Path, frames_dir: Path
) -> tuple[list[Path], ExtractedVideoRecord]:
    fix = "pass another --frames-dir or remove it"
    try:
        manifest: ExtractedVideoRecord = json.loads((frames_dir / MANIFEST).read_text())
        count = int(manifest["frames"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise FileExistsError(
            f"{frames_dir} exists but is not a finished extraction ({e}): {fix}"
        ) from e
    if differences := record_differences(
        {k: v for k, v in manifest.items() if k != "frames"}, _video_record(video)
    ):
        raise FileExistsError(
            f"{frames_dir} holds the frames of another video, or of {video.name} "
            f"before it changed ({'; '.join(differences)}): {fix}"
        )
    paths = [frames_dir / frame_file_name(i) for i in range(count)]
    expected = {p.name for p in paths} | {MANIFEST}
    present = {p.name for p in frames_dir.iterdir()}
    if present != expected or any(p.stat().st_size == 0 for p in paths):
        raise FileExistsError(
            f"{frames_dir} does not hold exactly the {count} frames its "
            f"{MANIFEST} lists, none empty: {fix}"
        )
    return paths, manifest
