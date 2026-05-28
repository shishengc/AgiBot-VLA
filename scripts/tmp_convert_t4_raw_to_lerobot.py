#!/usr/bin/env python3
"""Convert t4_raw episodes to LeRobot v2.1 format.

This is a one-off converter for /data/ShishengChen/Lerobot/junsheng/t4_raw.
It keeps only the three color camera videos, maps Chinese taskStep values to
two English drawer prompts, writes state/action in the same 16-D format as
t2_1, and scales the two gripper dimensions to [0, 1].
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq

import split_lerobot_episodes as splitter


DEFAULT_SOURCE_ROOT = Path("/data/ShishengChen/Lerobot/junsheng/t4_raw")
DEFAULT_OUTPUT_ROOT = Path("/data/ShishengChen/Lerobot/junsheng/t4")
DEFAULT_TEMPLATE_ROOT = Path("/data/ShishengChen/Lerobot/junsheng/t2_1")
GRIPPER_SCALE = 120.0

TASK_STEP_TO_PROMPT = {
    ("初始位置开始", "拉开抽屉", "复位"): "Pull open the drawer",
    ("初始位置开始", "关上抽屉", "复位"): "Push close the drawer",
}
TASKS = [
    "Pull open the drawer",
    "Push close the drawer",
]

VIDEO_KEY_MAP = {
    "observation.images.top_head": "observations.images.head_color",
    "observation.images.hand_left": "observations.images.hand_left_color",
    "observation.images.hand_right": "observations.images.hand_right_color",
}


def read_task_step(meta: dict[str, Any]) -> tuple[str, ...]:
    raw = meta.get("taskStep")
    if isinstance(raw, str):
        value = json.loads(raw)
    else:
        value = raw
    if not isinstance(value, list):
        raise ValueError(f"taskStep must decode to a list, got {raw!r}")
    return tuple(str(item) for item in value)


def prompt_from_meta(meta_path: Path) -> str:
    meta = json.loads(meta_path.read_text())
    task_step = read_task_step(meta)
    if task_step not in TASK_STEP_TO_PROMPT:
        raise ValueError(f"Unsupported taskStep in {meta_path}: {task_step!r}")
    return TASK_STEP_TO_PROMPT[task_step]


def discover_episode_dirs(source_root: Path) -> list[Path]:
    episode_dirs = []
    for meta_path in source_root.glob("*/*/metaInfo.json"):
        episode_dir = meta_path.parent
        if not (episode_dir / "data/chunk-000/episode_000000.parquet").exists():
            raise FileNotFoundError(f"Missing parquet for {episode_dir}")
        episode_dirs.append(episode_dir)
    if not episode_dirs:
        raise FileNotFoundError(f"No raw episodes found under {source_root}")
    return sorted(episode_dirs, key=lambda path: (path.parent.name, path.name))


def load_output_info_template(template_root: Path) -> dict[str, Any]:
    info_path = template_root / "meta/info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Template info.json not found: {info_path}")
    info = json.loads(info_path.read_text())
    features = info["features"]
    keep_features = {
        key: features[key]
        for key in [
            "observation.images.top_head",
            "observation.images.hand_left",
            "observation.images.hand_right",
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ]
    }
    info["features"] = keep_features
    info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    info["chunks_size"] = int(info.get("chunks_size", 1000))
    info["fps"] = int(info.get("fps", 30))
    info["robot_type"] = "A2D"
    info["codebase_version"] = "v2.1"
    return info


def make_output_info(template: dict[str, Any], total_episodes: int, total_frames: int) -> dict[str, Any]:
    info = json.loads(json.dumps(template))
    chunks_size = int(info["chunks_size"])
    video_count = len([key for key, feature in info["features"].items() if feature["dtype"] == "video"])
    info["total_episodes"] = total_episodes
    info["total_frames"] = total_frames
    info["total_tasks"] = len(TASKS)
    info["total_videos"] = total_episodes * video_count
    info["total_chunks"] = math.ceil(total_episodes / chunks_size) if total_episodes else 0
    info["splits"] = {"train": f"0:{total_episodes}"}
    return info


def state_from_raw_table(table: pq.Table) -> np.ndarray:
    data = table.to_pydict()
    arm = np.asarray(data["observation.state.arm.position"], dtype=np.float32)
    effector = np.asarray(data["observation.state.effector.position"], dtype=np.float32)
    if arm.ndim != 2 or arm.shape[1] != 14:
        raise ValueError(f"Expected arm position shape [N, 14], got {arm.shape}")
    if effector.ndim != 2 or effector.shape[1] != 2:
        raise ValueError(f"Expected effector position shape [N, 2], got {effector.shape}")
    state = np.concatenate([arm, effector], axis=1)
    state[:, -2:] = np.clip(state[:, -2:] / GRIPPER_SCALE, 0.0, 1.0)
    return state.astype(np.float32, copy=False)


def action_from_raw_table(table: pq.Table, state: np.ndarray) -> np.ndarray:
    column_names = set(table.column_names)
    if {"action.arm.position", "action.effector.position"}.issubset(column_names):
        data = table.to_pydict()
        arm = np.asarray(data["action.arm.position"], dtype=np.float32)
        effector = np.asarray(data["action.effector.position"], dtype=np.float32)
        action = np.concatenate([arm, effector], axis=1)
        action[:, -2:] = np.clip(action[:, -2:] / GRIPPER_SCALE, 0.0, 1.0)
        return action.astype(np.float32, copy=False)

    if "action" in column_names:
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if action.ndim != 2 or action.shape[1] != 16:
            raise ValueError(f"Expected action shape [N, 16], got {action.shape}")
        action[:, -2:] = np.clip(action[:, -2:] / GRIPPER_SCALE, 0.0, 1.0)
        return action.astype(np.float32, copy=False)

    if len(state) == 0:
        return state.copy()
    return np.concatenate([state[1:], state[-1:]], axis=0).astype(np.float32, copy=False)


def build_episode_data(
    raw_parquet: Path,
    episode_index: int,
    task_index: int,
    global_index: int,
    fps: int,
) -> dict[str, Any]:
    table = pq.read_table(raw_parquet)
    state = state_from_raw_table(table)
    action = action_from_raw_table(table, state)
    length = int(state.shape[0])
    if action.shape != state.shape:
        raise ValueError(f"action/state shape mismatch in {raw_parquet}: {action.shape} vs {state.shape}")

    return {
        "observation.state": state.tolist(),
        "action": action.tolist(),
        "timestamp": (np.arange(length, dtype=np.float32) / float(fps)).tolist(),
        "frame_index": np.arange(length, dtype=np.int64).tolist(),
        "episode_index": np.full(length, episode_index, dtype=np.int64).tolist(),
        "index": np.arange(global_index, global_index + length, dtype=np.int64).tolist(),
        "task_index": np.full(length, task_index, dtype=np.int64).tolist(),
    }


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sample_video_stats(video_path: Path, expected_frames: int, max_samples: int) -> dict[str, Any]:
    stats = splitter.VideoChannelStats(channels=3)
    sampled = splitter.sample_indices(0, expected_frames, max_samples)
    decoded = 0
    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        for decoded, frame in enumerate(container.decode(stream), start=1):
            frame_index = decoded - 1
            if frame_index in sampled:
                stats.update(frame.to_ndarray(format="rgb24"))
    finally:
        container.close()

    if decoded != expected_frames:
        raise RuntimeError(f"{video_path} decoded {decoded} frame(s), expected {expected_frames}.")
    return stats.to_lerobot_stats()


def source_video_path(episode_dir: Path, raw_key: str) -> Path:
    video_path = episode_dir / "videos/chunk-000" / raw_key / "episode_000000.mp4"
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    return video_path


def convert_dataset(
    source_root: Path,
    output_root: Path,
    template_root: Path,
    *,
    max_video_stat_samples: int,
) -> None:
    template_info = load_output_info_template(template_root)
    features = splitter.normalize_features(template_info["features"])
    fps = int(template_info["fps"])
    chunks_size = int(template_info["chunks_size"])
    episode_dirs = discover_episode_dirs(source_root)

    task_to_index = {task: index for index, task in enumerate(TASKS)}
    task_rows = [{"task_index": index, "task": task} for index, task in enumerate(TASKS)]
    episode_rows: list[dict[str, Any]] = []
    episode_stats_rows: list[dict[str, Any]] = []
    global_index = 0

    for episode_index, episode_dir in enumerate(episode_dirs):
        prompt = prompt_from_meta(episode_dir / "metaInfo.json")
        task_index = task_to_index[prompt]
        raw_parquet = episode_dir / "data/chunk-000/episode_000000.parquet"
        data = build_episode_data(raw_parquet, episode_index, task_index, global_index, fps)
        length = len(data["timestamp"])

        stats = splitter.compute_episode_stats(splitter.stats_arrays(data, features), features)
        for out_video_key, raw_video_key in VIDEO_KEY_MAP.items():
            src_video = source_video_path(episode_dir, raw_video_key)
            dst_video = output_root / template_info["video_path"].format(
                episode_chunk=episode_index // chunks_size,
                episode_index=episode_index,
                video_key=out_video_key,
            )
            link_or_copy(src_video, dst_video)
            stats[out_video_key] = sample_video_stats(src_video, length, max_video_stat_samples)

        out_data_path = output_root / template_info["data_path"].format(
            episode_chunk=episode_index // chunks_size,
            episode_index=episode_index,
        )
        splitter.write_episode_parquet(out_data_path, data, features)

        episode_rows.append({"episode_index": episode_index, "tasks": [prompt], "length": length})
        episode_stats_rows.append({"episode_index": episode_index, "stats": stats})
        global_index += length

        if (episode_index + 1) % 10 == 0 or episode_index + 1 == len(episode_dirs):
            print(f"Converted {episode_index + 1}/{len(episode_dirs)} episode(s)")

    output_info = make_output_info(template_info, len(episode_rows), global_index)
    splitter.write_json(output_root / "meta/info.json", output_info)
    splitter.write_jsonl(output_root / "meta/tasks.jsonl", task_rows)
    splitter.write_jsonl(output_root / "meta/episodes.jsonl", episode_rows)
    splitter.write_jsonl(output_root / "meta/episodes_stats.jsonl", episode_stats_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--template-root", type=Path, default=DEFAULT_TEMPLATE_ROOT)
    parser.add_argument("--max-video-stat-samples", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tmp_root = args.output_root.with_name(f"{args.output_root.name}.tmp")
    if args.output_root.exists() or tmp_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.output_root} or {tmp_root} already exists; pass --overwrite to replace.")
        shutil.rmtree(args.output_root, ignore_errors=True)
        shutil.rmtree(tmp_root, ignore_errors=True)

    convert_dataset(
        args.source_root,
        tmp_root,
        args.template_root,
        max_video_stat_samples=args.max_video_stat_samples,
    )
    tmp_root.rename(args.output_root)
    print(f"Wrote converted dataset to {args.output_root}")


if __name__ == "__main__":
    main()
