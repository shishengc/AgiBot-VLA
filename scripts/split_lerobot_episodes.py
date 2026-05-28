#!/usr/bin/env python3
"""Split LeRobot v2.1 episodes into shorter task-aligned episodes.

The split plan is a JSON file. The most common form is:

{
  "copy_unspecified": true,
  "episodes": {
    "0": {
      "cut_times_sec": [12.3, 28.0, 43.5],
      "tasks": "auto"
    }
  }
}

Set "copy_unspecified" to false, or pass --no-copy-unspecified, to write only
the episodes listed in the plan. This is useful when annotating and splitting a
task subset.

For an episode whose original task contains four sentences, three cut times
produce four output episodes and the short task prompts are assigned in sentence
order. T2 bearing tasks can use the bearing_grasp_place strategy to repeat
grasp/place prompts while skipping the move sentence. T3 screw tasks can use
tagged cuts such as "13-l" and "24-l"; the tag after "-" selects long/short
screw and consecutive pairs are mapped to grasp/place. Explicit task overrides
are also supported:

{
  "episodes": {
    "episode_000000": {
      "cut_frames": [360, 840, 1305],
      "tasks": ["Open the toolbox.", "Take the screwdriver out of the toolbox.", "...", "..."]
    }
  }
}
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import datasets
import numpy as np
import pyarrow.parquet as pq
from lerobot.common.datasets.compute_stats import compute_episode_stats
from lerobot.common.datasets.lerobot_dataset import get_hf_features_from_features


DEFAULT_SOURCE_ROOT = Path("/data/ShishengChen/Lerobot/junsheng/go1")
DEFAULT_OUTPUT_ROOT = Path("/data/ShishengChen/Lerobot/junsheng/go1_split")
BEARING_TASK_IDS = {"T2-1", "T2-2"}
SCREW_TASK_IDS = {"T3-1", "T3-2"}


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    task: str


class VideoChannelStats:
    def __init__(self, channels: int = 3) -> None:
        self.channels = channels
        self.min = np.full(channels, np.inf, dtype=np.float64)
        self.max = np.full(channels, -np.inf, dtype=np.float64)
        self.sum = np.zeros(channels, dtype=np.float64)
        self.sumsq = np.zeros(channels, dtype=np.float64)
        self.pixel_count = 0
        self.frame_count = 0

    def update(self, frame_rgb: np.ndarray) -> None:
        pixels = frame_rgb.reshape(-1, self.channels)
        self.min = np.minimum(self.min, pixels.min(axis=0) / 255.0)
        self.max = np.maximum(self.max, pixels.max(axis=0) / 255.0)
        pixel_sum = pixels.sum(axis=0, dtype=np.float64)
        pixel_sumsq = np.square(pixels, dtype=np.float64).sum(axis=0)
        self.sum += pixel_sum / 255.0
        self.sumsq += pixel_sumsq / (255.0 * 255.0)
        self.pixel_count += pixels.shape[0]
        self.frame_count += 1

    def to_lerobot_stats(self) -> dict[str, Any]:
        if self.frame_count == 0 or self.pixel_count == 0:
            raise ValueError("Cannot build video stats without sampled frames.")
        mean = self.sum / self.pixel_count
        var = np.maximum(self.sumsq / self.pixel_count - np.square(mean), 0.0)
        std = np.sqrt(var)
        return {
            "min": self.min.reshape(self.channels, 1, 1),
            "max": self.max.reshape(self.channels, 1, 1),
            "mean": mean.reshape(self.channels, 1, 1),
            "std": std.reshape(self.channels, 1, 1),
            "count": np.asarray([self.frame_count], dtype=np.int64),
        }


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(jsonable(value), f, ensure_ascii=False, indent=4)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(jsonable(row), ensure_ascii=False))
            f.write("\n")


def normalize_features(features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    normalized = {}
    for key, feature in features.items():
        item = dict(feature)
        item["shape"] = tuple(item["shape"])
        normalized[key] = item
    return normalized


def parse_episode_key(key: str | int) -> int:
    if isinstance(key, int):
        return key
    text = str(key)
    if text.isdigit():
        return int(text)
    match = re.fullmatch(r"episode_(\d+)(?:\.mp4|\.parquet)?", text)
    if match:
        return int(match.group(1))
    raise ValueError(f"Invalid episode key: {key!r}")


def split_sentences(task: str) -> list[str]:
    sentences = []
    for sentence in re.split(r"(?<=\.)\s+", task.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        if not sentence.endswith("."):
            sentence = f"{sentence}."
        sentences.append(sentence)
    return sentences


def parse_duration_seconds(value: Any) -> float:
    text = str(value).strip()
    if ":" not in text:
        return float(text)
    parts = [float(part) for part in text.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60.0 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return hours * 3600.0 + minutes * 60.0 + seconds
    raise ValueError(f"Invalid time value: {value!r}")


def normalize_task_id(value: Any) -> str:
    return str(value or "").strip().upper()


def normalize_cut_label(label: Any) -> str | None:
    if label is None:
        return None
    text = str(label).strip().lower()
    if not text:
        return None
    normalized = re.sub(r"[\s_-]+", "_", text)
    aliases = {
        "l": "l",
        "long": "l",
        "long_screw": "l",
        "longscrew": "l",
        "s": "s",
        "short": "s",
        "short_screw": "s",
        "shortscrew": "s",
    }
    return aliases.get(normalized, normalized)


def normalize_screw_label(label: Any) -> str:
    normalized = normalize_cut_label(label)
    if normalized not in {"l", "s"}:
        raise ValueError(f"Screw cut labels must be l/long or s/short, got {label!r}.")
    return normalized


def split_cut_marker(value: Any, *, values_are_seconds: bool) -> tuple[int | float, str | None]:
    if isinstance(value, str):
        text = value.strip()
        match = re.fullmatch(r"(.+?)\s*[-_]\s*([A-Za-z][A-Za-z_\-\s]*)", text)
        if match:
            raw_value, raw_label = match.groups()
            number = parse_duration_seconds(raw_value) if values_are_seconds else float(raw_value)
            return number, normalize_cut_label(raw_label)
        number = parse_duration_seconds(text) if values_are_seconds else float(text)
        return number, None
    return float(value), None


def parse_cut_values(values: Any, fps: int, *, values_are_seconds: bool) -> tuple[list[int], list[str] | None]:
    if isinstance(values, (str, int, float)):
        raw_values = [values]
    else:
        raw_values = list(values)

    cuts: list[int] = []
    labels: list[str | None] = []
    for value in raw_values:
        raw_cut, label = split_cut_marker(value, values_are_seconds=values_are_seconds)
        cut = int(round(float(raw_cut) * fps)) if values_are_seconds else int(round(float(raw_cut)))
        cuts.append(cut)
        labels.append(label)

    if any(label is not None for label in labels):
        if any(label is None for label in labels):
            raise ValueError(f"Either tag every cut or none of them: {raw_values!r}")
        return cuts, [str(label) for label in labels]
    return cuts, None


def read_cut_labels(plan: dict[str, Any], expected_count: int, labels_from_values: list[str] | None) -> list[str] | None:
    raw_labels = None
    for key in ("cut_labels", "cut_tags", "cut_objects", "cut_screw_types"):
        if key in plan:
            raw_labels = plan[key]
            break

    if raw_labels is None:
        return labels_from_values
    if labels_from_values is not None:
        raise ValueError("Use either tagged cut values like '13-l' or a separate cut_labels field, not both.")

    labels = [normalize_cut_label(label) for label in raw_labels]
    if any(label is None for label in labels):
        raise ValueError(f"cut_labels must not contain empty labels: {raw_labels!r}")
    if len(labels) != expected_count:
        raise ValueError(f"Expected {expected_count} cut label(s), got {len(labels)}: {raw_labels!r}")
    return [str(label) for label in labels]


def task_for_episode(episode_row: dict[str, Any]) -> str:
    tasks = episode_row.get("tasks") or []
    if len(tasks) != 1:
        raise ValueError(f"Expected exactly one task for episode {episode_row.get('episode_index')}: {tasks}")
    return tasks[0]


def build_segments(
    episode_index: int,
    episode_length: int,
    original_task: str,
    plan: dict[str, Any] | None,
    fps: int,
    clamp_cuts: bool,
) -> list[Segment]:
    if plan is None:
        return [Segment(0, episode_length, original_task)]

    explicit_segments = plan.get("segments")
    if explicit_segments is not None:
        boundaries: list[tuple[int, int]] = []
        explicit_tasks: list[str | None] = []
        for raw_segment in explicit_segments:
            start = frame_value(raw_segment, "start", fps)
            end = frame_value(raw_segment, "end", fps)
            boundaries.append((start, end))
            explicit_tasks.append(raw_segment.get("task"))
        tasks = resolve_segment_tasks(plan, original_task, len(boundaries), explicit_tasks, cut_labels=None)
        return validate_segments(episode_index, episode_length, boundaries, tasks, clamp_cuts)

    cut_frames = plan.get("cut_frames")
    cut_times = (
        plan.get("cut_times_sec")
        or plan.get("cut_times")
        or plan.get("cut_seconds")
        or plan.get("cuts_sec")
        or plan.get("cuts")
    )
    if cut_frames is None and cut_times is None:
        raise ValueError(f"Episode {episode_index} has a split plan but no cut_frames/cut_times_sec/segments.")
    if cut_frames is not None and cut_times is not None:
        raise ValueError(f"Episode {episode_index} specifies both cut_frames and cut_times_sec.")

    if cut_times is not None:
        cuts, labels_from_values = parse_cut_values(cut_times, fps, values_are_seconds=True)
    else:
        cuts, labels_from_values = parse_cut_values(cut_frames, fps, values_are_seconds=False)
    cut_labels = read_cut_labels(plan, len(cuts), labels_from_values)
    boundaries = list(zip([0, *cuts], [*cuts, episode_length]))
    tasks = resolve_segment_tasks(plan, original_task, len(boundaries), explicit_tasks=None, cut_labels=cut_labels)
    return validate_segments(episode_index, episode_length, boundaries, tasks, clamp_cuts)


def frame_value(raw_segment: dict[str, Any], endpoint: str, fps: int) -> int:
    frame_key = f"{endpoint}_frame"
    sec_key = f"{endpoint}_sec"
    if frame_key in raw_segment:
        return int(raw_segment[frame_key])
    if sec_key in raw_segment:
        return int(round(float(raw_segment[sec_key]) * fps))
    raise ValueError(f"Segment is missing {frame_key} or {sec_key}: {raw_segment}")


def resolve_segment_tasks(
    plan: dict[str, Any],
    original_task: str,
    num_segments: int,
    explicit_tasks: list[str | None] | None,
    cut_labels: list[str] | None,
) -> list[str]:
    tasks_value = plan.get("tasks", "auto")
    if explicit_tasks is not None and any(task is not None for task in explicit_tasks):
        if tasks_value != "auto":
            raise ValueError("Use either plan-level tasks or per-segment task, not both.")
        tasks = [task.strip() if task is not None else "" for task in explicit_tasks]
        if any(not task for task in tasks):
            raise ValueError("Every explicit segment must include a non-empty task when using per-segment tasks.")
    elif isinstance(tasks_value, list):
        tasks = [str(task).strip() for task in tasks_value]
    elif isinstance(tasks_value, str):
        tasks = resolve_auto_segment_tasks(plan, original_task, num_segments, tasks_value, cut_labels)
    else:
        raise ValueError("'tasks' must be a string strategy or a list of short task prompts.")

    if len(tasks) != num_segments:
        raise ValueError(
            f"Task/segment count mismatch: got {len(tasks)} tasks for {num_segments} segments. "
            f"Original task: {original_task!r}"
        )
    return tasks


def resolve_auto_segment_tasks(
    plan: dict[str, Any],
    original_task: str,
    num_segments: int,
    tasks_value: str,
    cut_labels: list[str] | None,
) -> list[str]:
    strategy = normalize_task_strategy(plan.get("task_strategy") or plan.get("task_mode") or tasks_value)
    if strategy == "auto":
        if cut_labels and is_screw_task(plan, original_task):
            strategy = "screw_markers"
        elif is_bearing_task(plan, original_task) and len(split_sentences(original_task)) != num_segments:
            strategy = "bearing_grasp_place"
        else:
            strategy = "sentences"

    if strategy == "sentences":
        return split_sentences(original_task)
    if strategy == "bearing_grasp_place":
        return bearing_grasp_place_tasks(original_task, num_segments)
    if strategy == "screw_markers":
        return screw_marker_tasks(plan, original_task, num_segments, cut_labels)
    raise ValueError(f"Unknown task strategy: {strategy!r}")


def normalize_task_strategy(value: Any) -> str:
    text = str(value or "auto").strip().lower().replace("-", "_")
    aliases = {
        "auto": "auto",
        "sentence": "sentences",
        "sentences": "sentences",
        "sentence_auto": "sentences",
        "bearing": "bearing_grasp_place",
        "bearing_grasp_place": "bearing_grasp_place",
        "t2": "bearing_grasp_place",
        "screw": "screw_markers",
        "screw_markers": "screw_markers",
        "tagged_screw": "screw_markers",
        "t3": "screw_markers",
    }
    return aliases.get(text, text)


def is_bearing_task(plan: dict[str, Any], original_task: str) -> bool:
    task_id = normalize_task_id(plan.get("task_id"))
    text = original_task.lower()
    return task_id in BEARING_TASK_IDS or (
        "bearing" in text and "grasp the bearing" in text and "place the bearing" in text
    )


def is_screw_task(plan: dict[str, Any], original_task: str) -> bool:
    task_id = normalize_task_id(plan.get("task_id"))
    text = original_task.lower()
    return task_id in SCREW_TASK_IDS or ("long screw" in text and "short screw" in text)


def bearing_grasp_place_tasks(original_task: str, num_segments: int) -> list[str]:
    if num_segments % 2 != 0:
        raise ValueError(
            f"bearing_grasp_place requires an even number of segments, got {num_segments}. "
            "For two bearings, provide three cut points to create four segments."
        )

    sentences = split_sentences(original_task)
    grasp = first_sentence_containing(sentences, "grasp the bearing")
    place = first_sentence_containing(sentences, "place the bearing")
    if grasp is None or place is None:
        raise ValueError(f"Could not extract bearing grasp/place prompts from task: {original_task!r}")
    return [grasp if index % 2 == 0 else place for index in range(num_segments)]


def first_sentence_containing(sentences: list[str], text: str) -> str | None:
    text = text.lower()
    for sentence in sentences:
        if text in sentence.lower():
            return sentence
    return None


def screw_marker_tasks(
    plan: dict[str, Any],
    original_task: str,
    num_segments: int,
    cut_labels: list[str] | None,
) -> list[str]:
    segment_labels = read_segment_screw_labels(plan, num_segments, cut_labels)
    task_map = screw_task_map(original_task)

    tasks = []
    for index, label in enumerate(segment_labels):
        action = "grasp" if index % 2 == 0 else "place"
        tasks.append(task_map[(label, action)])
    return tasks


def read_segment_screw_labels(
    plan: dict[str, Any],
    num_segments: int,
    cut_labels: list[str] | None,
) -> list[str]:
    raw_segment_labels = None
    for key in ("segment_labels", "segment_tags", "segment_objects", "segment_screw_types"):
        if key in plan:
            raw_segment_labels = plan[key]
            break

    if raw_segment_labels is not None:
        if cut_labels is not None:
            raise ValueError("Use either cut labels or segment_labels for screw task matching, not both.")
        segment_labels = [normalize_screw_label(label) for label in raw_segment_labels]
        if len(segment_labels) != num_segments:
            raise ValueError(
                f"Expected {num_segments} segment label(s), got {len(segment_labels)}: {raw_segment_labels!r}"
            )
    else:
        if cut_labels is None:
            raise ValueError(
                "screw_markers requires labels such as '13-l'/'24-s', a cut_labels field, "
                "or explicit segment_labels."
            )
        labels = [normalize_screw_label(label) for label in cut_labels]
        if len(labels) == num_segments:
            segment_labels = labels
        elif len(labels) == num_segments - 1:
            # cut labels annotate the segment ending at each cut. The final
            # segment has no cut endpoint, so infer its object from the prior
            # label to complete the grasp/place pair.
            segment_labels = [*labels, labels[-1]]
        else:
            raise ValueError(
                f"Expected {num_segments - 1} cut label(s) or {num_segments} segment label(s), "
                f"got {len(labels)}: {cut_labels!r}"
            )

    if len(segment_labels) % 2 != 0:
        raise ValueError(
            f"screw_markers requires an even number of operation segments, got {len(segment_labels)}. "
            "With cut_times, omit a final cut after the last operation so the final segment can be inferred."
        )
    for pair_start in range(0, len(segment_labels), 2):
        first = segment_labels[pair_start]
        second = segment_labels[pair_start + 1]
        if first != second:
            raise ValueError(
                "Screw labels must appear in consecutive pairs: "
                f"segments {pair_start} and {pair_start + 1} are {first!r}/{second!r}."
            )
    return segment_labels


def screw_task_map(original_task: str) -> dict[tuple[str, str], str]:
    task_map: dict[tuple[str, str], str] = {}
    for sentence in split_sentences(original_task):
        lower = sentence.lower()
        if "long screw" in lower:
            screw_label = "l"
        elif "short screw" in lower:
            screw_label = "s"
        else:
            continue

        if lower.startswith("grasp "):
            action = "grasp"
        elif lower.startswith("place "):
            action = "place"
        else:
            continue
        task_map[(screw_label, action)] = sentence

    missing = [
        f"{label}/{action}"
        for label in ("l", "s")
        for action in ("grasp", "place")
        if (label, action) not in task_map
    ]
    if missing:
        raise ValueError(f"Could not extract screw prompts for {', '.join(missing)} from task: {original_task!r}")
    return task_map


def validate_segments(
    episode_index: int,
    episode_length: int,
    boundaries: list[tuple[int, int]],
    tasks: list[str],
    clamp_cuts: bool,
) -> list[Segment]:
    segments = []
    previous_end = -1
    for (start, end), task in zip(boundaries, tasks):
        if clamp_cuts:
            start = min(max(start, 0), episode_length)
            end = min(max(end, 0), episode_length)
        if start < 0 or end > episode_length:
            raise ValueError(
                f"Episode {episode_index} segment [{start}, {end}) is outside [0, {episode_length})."
            )
        if end <= start:
            raise ValueError(f"Episode {episode_index} has an empty or negative segment [{start}, {end}).")
        if start < previous_end:
            raise ValueError(f"Episode {episode_index} has overlapping or unsorted segments.")
        previous_end = end
        segments.append(Segment(start, end, task))
    return segments


def get_episode_data_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunk = episode_index // int(info["chunks_size"])
    rel = info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)
    return root / rel


def get_episode_video_path(root: Path, info: dict[str, Any], episode_index: int, video_key: str) -> Path:
    chunk = episode_index // int(info["chunks_size"])
    rel = info["video_path"].format(episode_chunk=chunk, episode_index=episode_index, video_key=video_key)
    return root / rel


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def slice_episode_data(
    parquet_path: Path,
    segment: Segment,
    new_episode_index: int,
    new_task_index: int,
    global_index: int,
    fps: int,
) -> dict[str, Any]:
    table = pq.read_table(parquet_path)
    length = segment.end - segment.start
    data = table.slice(segment.start, length).to_pydict()
    data["timestamp"] = (np.arange(length, dtype=np.float32) / float(fps)).tolist()
    data["frame_index"] = np.arange(length, dtype=np.int64).tolist()
    data["episode_index"] = np.full(length, new_episode_index, dtype=np.int64).tolist()
    data["index"] = np.arange(global_index, global_index + length, dtype=np.int64).tolist()
    data["task_index"] = np.full(length, new_task_index, dtype=np.int64).tolist()
    return data


def stats_arrays(data: dict[str, Any], features: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    arrays = {}
    for key, value in data.items():
        feature = features.get(key)
        if feature is None or feature["dtype"] == "video":
            continue
        dtype = np.float32 if feature["dtype"].startswith("float") else np.int64
        arrays[key] = np.asarray(value, dtype=dtype)
    return arrays


def write_episode_parquet(path: Path, data: dict[str, Any], features: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hf_features = get_hf_features_from_features(features)
    dataset = datasets.Dataset.from_dict(data, features=hf_features)
    dataset.to_parquet(str(path))


def sample_indices(start: int, end: int, max_samples: int) -> set[int]:
    length = end - start
    if length <= 0:
        return set()
    count = min(max_samples, length)
    return set(np.linspace(start, end - 1, num=count, dtype=np.int64).tolist())


def write_video_segments(
    src_path: Path,
    segment_paths: list[tuple[Segment, Path]],
    fps: int,
    codec: str,
    max_stat_samples: int,
) -> list[dict[str, Any]]:
    if not segment_paths:
        return []

    for _, dst_path in segment_paths:
        dst_path.parent.mkdir(parents=True, exist_ok=True)

    container = av.open(str(src_path))
    in_stream = container.streams.video[0]
    src_width = int(in_stream.codec_context.width)
    src_height = int(in_stream.codec_context.height)
    src_pix_fmt = in_stream.codec_context.pix_fmt or "yuv420p"

    outputs = []
    stats = []
    sampled = []
    for segment, dst_path in segment_paths:
        out_container = av.open(str(dst_path), mode="w")
        out_stream = out_container.add_stream(codec, rate=fps)
        out_stream.width = src_width
        out_stream.height = src_height
        out_stream.pix_fmt = src_pix_fmt
        if codec in {"libx264", "h264"}:
            out_stream.options = {"preset": "ultrafast", "crf": "23"}
        outputs.append((segment, out_container, out_stream))
        stats.append(VideoChannelStats(channels=3))
        sampled.append(sample_indices(segment.start, segment.end, max_stat_samples))

    max_end = max(segment.end for segment, _ in segment_paths)
    segment_cursor = 0
    written_frames = [0 for _ in segment_paths]

    try:
        for frame_index, frame in enumerate(container.decode(in_stream)):
            if frame_index >= max_end:
                break
            while segment_cursor < len(outputs) and frame_index >= outputs[segment_cursor][0].end:
                segment_cursor += 1
            if segment_cursor >= len(outputs):
                continue
            segment, out_container, out_stream = outputs[segment_cursor]
            if segment.start <= frame_index < segment.end:
                if frame_index in sampled[segment_cursor]:
                    stats[segment_cursor].update(frame.to_ndarray(format="rgb24"))
                clean_frame = frame.reformat(width=src_width, height=src_height, format=src_pix_fmt)
                clean_frame.pts = written_frames[segment_cursor]
                clean_frame.time_base = Fraction(1, fps)
                for packet in out_stream.encode(clean_frame):
                    out_container.mux(packet)
                written_frames[segment_cursor] += 1
    finally:
        container.close()
        for _, out_container, out_stream in outputs:
            for packet in out_stream.encode():
                out_container.mux(packet)
            out_container.close()

    for (segment, dst_path), count in zip(segment_paths, written_frames):
        expected = segment.end - segment.start
        if count != expected:
            raise RuntimeError(f"{src_path} -> {dst_path} wrote {count} frames, expected {expected}.")

    return [channel_stats.to_lerobot_stats() for channel_stats in stats]


def make_output_info(
    source_info: dict[str, Any],
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    total_videos: int,
) -> dict[str, Any]:
    info = json.loads(json.dumps(source_info))
    chunks_size = int(info["chunks_size"])
    info["total_episodes"] = total_episodes
    info["total_frames"] = total_frames
    info["total_tasks"] = total_tasks
    info["total_videos"] = total_videos
    info["total_chunks"] = math.ceil(total_episodes / chunks_size) if total_episodes else 0
    info["splits"] = {"train": f"0:{total_episodes}"}
    return info


def load_plan(plan_path: Path, copy_unspecified_override: bool | None = None) -> tuple[dict[int, dict[str, Any]], bool]:
    raw = read_json(plan_path)
    copy_unspecified = (
        copy_unspecified_override if copy_unspecified_override is not None else bool(raw.get("copy_unspecified", True))
    )
    raw_episodes = raw.get("episodes", raw)
    if not isinstance(raw_episodes, dict):
        raise ValueError("Split plan must contain an object at top level or in 'episodes'.")
    episodes = {}
    for key, value in raw_episodes.items():
        if key == "copy_unspecified":
            continue
        episodes[parse_episode_key(key)] = value
    return episodes, copy_unspecified


def convert_dataset(
    source_root: Path,
    output_root: Path,
    plan_path: Path,
    *,
    codec: str,
    clamp_cuts: bool,
    copy_unspecified_override: bool | None,
    dry_run: bool,
    max_video_stat_samples: int,
) -> None:
    source_info = read_json(source_root / "meta" / "info.json")
    features = normalize_features(source_info["features"])
    fps = int(source_info["fps"])
    chunks_size = int(source_info["chunks_size"])
    video_keys = [key for key, ft in features.items() if ft["dtype"] == "video"]
    episodes = {row["episode_index"]: row for row in read_jsonl(source_root / "meta" / "episodes.jsonl")}
    source_stats = {row["episode_index"]: row["stats"] for row in read_jsonl(source_root / "meta" / "episodes_stats.jsonl")}
    split_plan, copy_unspecified = load_plan(plan_path, copy_unspecified_override=copy_unspecified_override)

    if not copy_unspecified:
        episode_indices = sorted(split_plan)
    else:
        episode_indices = sorted(episodes)

    task_to_index: dict[str, int] = {}
    task_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    episode_stats_rows: list[dict[str, Any]] = []
    global_index = 0
    new_episode_index = 0

    def ensure_task(task: str) -> int:
        if task not in task_to_index:
            task_index = len(task_to_index)
            task_to_index[task] = task_index
            task_rows.append({"task_index": task_index, "task": task})
        return task_to_index[task]

    for source_episode_index in episode_indices:
        if source_episode_index not in episodes:
            raise KeyError(f"Episode {source_episode_index} is not present in source episodes.jsonl.")
        episode_row = episodes[source_episode_index]
        original_task = task_for_episode(episode_row)
        source_length = int(episode_row["length"])
        plan = split_plan.get(source_episode_index)
        segments = build_segments(source_episode_index, source_length, original_task, plan, fps, clamp_cuts)
        source_parquet_path = get_episode_data_path(source_root, source_info, source_episode_index)

        if dry_run:
            print(f"episode_{source_episode_index:06d}: {source_length} frames -> {len(segments)} segment(s)")
            for segment in segments:
                print(f"  [{segment.start}, {segment.end}) {segment.task}")
            continue

        segment_video_stats: dict[tuple[int, str], dict[str, Any]] = {}
        if len(segments) == 1 and segments[0].start == 0 and segments[0].end == source_length:
            for video_key in video_keys:
                src_video = get_episode_video_path(source_root, source_info, source_episode_index, video_key)
                dst_video = get_episode_video_path(output_root, source_info, new_episode_index, video_key)
                link_or_copy(src_video, dst_video)
                segment_video_stats[(0, video_key)] = source_stats[source_episode_index][video_key]
        else:
            for video_key in video_keys:
                src_video = get_episode_video_path(source_root, source_info, source_episode_index, video_key)
                segment_paths = []
                for offset, segment in enumerate(segments):
                    target_episode_index = new_episode_index + offset
                    dst_video = get_episode_video_path(output_root, source_info, target_episode_index, video_key)
                    segment_paths.append((segment, dst_video))
                stats_list = write_video_segments(src_video, segment_paths, fps, codec, max_video_stat_samples)
                for offset, stats in enumerate(stats_list):
                    segment_video_stats[(offset, video_key)] = stats

        for offset, segment in enumerate(segments):
            task_index = ensure_task(segment.task)
            target_episode_index = new_episode_index + offset
            segment_length = segment.end - segment.start
            data = slice_episode_data(
                source_parquet_path,
                segment,
                target_episode_index,
                task_index,
                global_index,
                fps,
            )
            stats = compute_episode_stats(stats_arrays(data, features), features)
            for video_key in video_keys:
                stats[video_key] = segment_video_stats[(offset, video_key)]

            out_data_path = output_root / source_info["data_path"].format(
                episode_chunk=target_episode_index // chunks_size,
                episode_index=target_episode_index,
            )
            write_episode_parquet(out_data_path, data, features)

            episode_rows.append(
                {"episode_index": target_episode_index, "tasks": [segment.task], "length": segment_length}
            )
            episode_stats_rows.append({"episode_index": target_episode_index, "stats": stats})
            global_index += segment_length

        new_episode_index += len(segments)

    if dry_run:
        return

    output_info = make_output_info(
        source_info,
        total_episodes=len(episode_rows),
        total_frames=global_index,
        total_tasks=len(task_rows),
        total_videos=len(episode_rows) * len(video_keys),
    )
    write_json(output_root / "meta" / "info.json", output_info)
    write_jsonl(output_root / "meta" / "tasks.jsonl", task_rows)
    write_jsonl(output_root / "meta" / "episodes.jsonl", episode_rows)
    write_jsonl(output_root / "meta" / "episodes_stats.jsonl", episode_stats_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--plan", type=Path, required=True, help="JSON split plan.")
    parser.add_argument("--codec", default="libx264", help="PyAV video encoder codec.")
    parser.add_argument("--max-video-stat-samples", type=int, default=100)
    parser.add_argument("--clamp-cuts", action="store_true", help="Clamp out-of-range cuts to episode bounds.")
    parser.add_argument(
        "--copy-unspecified",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override plan copy_unspecified. Use --no-copy-unspecified to output only "
            "episodes listed in the plan."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the split plan without writing files.")
    parser.add_argument("--overwrite", action="store_true", help="Remove an existing output/temp directory first.")
    return parser.parse_args()


def main() -> None:
    datasets.disable_progress_bar()
    args = parse_args()

    tmp_root = args.output_root.with_name(f"{args.output_root.name}.tmp")
    if not args.dry_run:
        if args.overwrite:
            shutil.rmtree(args.output_root, ignore_errors=True)
            shutil.rmtree(tmp_root, ignore_errors=True)
        elif args.output_root.exists() or tmp_root.exists():
            raise FileExistsError(f"{args.output_root} or {tmp_root} already exists; pass --overwrite to replace.")

    target_root = tmp_root if not args.dry_run else args.output_root
    convert_dataset(
        args.source_root,
        target_root,
        args.plan,
        codec=args.codec,
        clamp_cuts=args.clamp_cuts,
        copy_unspecified_override=args.copy_unspecified,
        dry_run=args.dry_run,
        max_video_stat_samples=args.max_video_stat_samples,
    )
    if not args.dry_run:
        tmp_root.rename(args.output_root)
        print(f"Wrote split dataset to {args.output_root}")


if __name__ == "__main__":
    main()
