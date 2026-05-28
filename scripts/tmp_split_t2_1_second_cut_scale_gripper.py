#!/usr/bin/env python3
"""One-off T2-1 split with gripper normalization.

This script reads Split_Video.xlsx, keeps only T2-1 rows, uses only the second
cut_time value, and writes two output episodes per source episode. Both output
segments use the same task prompt. The last two effector dimensions in
observation.state and action are scaled from [0, 120] to [0, 1].
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

import split_lerobot_episodes as splitter
import split_plan_table_to_json as table_converter


DEFAULT_PROMPT = "Grasp the bearing on the desktop, place the bearing into the bearing seat."
DEFAULT_SOURCE_ROOT = Path("/data/ShishengChen/Lerobot/junsheng/go1")
DEFAULT_OUTPUT_ROOT = Path("/data/ShishengChen/Lerobot/junsheng/t2_1")
DEFAULT_TABLE = Path("/code/AgiBot-VLA/scripts/Split_Video.xlsx")
DEFAULT_PLAN_OUT = Path("/tmp/t2_1_second_cut_plan.json")
GRIPPER_SCALE = 120.0


def episode_number(key: str | int) -> int:
    return splitter.parse_episode_key(key)


def build_second_cut_plan(table_path: Path, prompt: str) -> dict[str, Any]:
    rows = table_converter.read_table(table_path)
    raw_plan = table_converter.rows_to_plan(rows, copy_unspecified=False, tasks="auto")

    episodes: dict[str, dict[str, Any]] = {}
    for episode_key, episode_plan in raw_plan["episodes"].items():
        task_id = str(episode_plan.get("task_id", "")).strip().upper()
        if task_id != "T2-1":
            continue

        cut_times = episode_plan.get("cut_times_sec") or []
        if len(cut_times) < 2:
            raise ValueError(f"{episode_key} has fewer than two cut_time values: {cut_times!r}")

        episodes[episode_key] = {
            "cut_times_sec": [float(cut_times[1])],
            "tasks": [prompt, prompt],
            "task_id": "T2-1",
        }

    if not episodes:
        raise ValueError(f"No T2-1 rows with cut times were found in {table_path}.")

    return {
        "copy_unspecified": False,
        "episodes": dict(sorted(episodes.items(), key=lambda item: episode_number(item[0]))),
    }


def effector_indices(feature: dict[str, Any]) -> list[int]:
    names = feature.get("names") or []
    indices = [
        index
        for index, name in enumerate(names)
        if str(name) in {"left_effector_position", "right_effector_position"}
    ]
    if indices:
        if len(indices) != 2:
            raise ValueError(f"Expected two effector dimensions, found {indices}: {names!r}")
        return indices

    shape = feature.get("shape") or []
    if len(shape) == 1 and int(shape[0]) >= 2:
        return [int(shape[0]) - 2, int(shape[0]) - 1]
    raise ValueError(f"Cannot infer effector dimensions from feature: {feature!r}")


def scale_gripper_columns(data: dict[str, Any], features: dict[str, dict[str, Any]]) -> None:
    for key in ("observation.state", "action"):
        if key not in data:
            continue

        indices = effector_indices(features[key])
        values = np.asarray(data[key], dtype=np.float32)
        values[:, indices] = np.clip(values[:, indices] / GRIPPER_SCALE, 0.0, 1.0)
        data[key] = values.tolist()


def convert_dataset(
    source_root: Path,
    output_root: Path,
    plan: dict[str, Any],
    *,
    codec: str,
    max_video_stat_samples: int,
    clamp_cuts: bool,
) -> None:
    source_info = splitter.read_json(source_root / "meta" / "info.json")
    features = splitter.normalize_features(source_info["features"])
    fps = int(source_info["fps"])
    chunks_size = int(source_info["chunks_size"])
    video_keys = [key for key, feature in features.items() if feature["dtype"] == "video"]
    episodes = {row["episode_index"]: row for row in splitter.read_jsonl(source_root / "meta" / "episodes.jsonl")}

    split_plan = {
        episode_number(key): value
        for key, value in plan["episodes"].items()
    }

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

    for source_episode_index in sorted(split_plan):
        if source_episode_index not in episodes:
            raise KeyError(f"Episode {source_episode_index} is not present in source episodes.jsonl.")

        episode_row = episodes[source_episode_index]
        original_task = splitter.task_for_episode(episode_row)
        source_length = int(episode_row["length"])
        segments = splitter.build_segments(
            source_episode_index,
            source_length,
            original_task,
            split_plan[source_episode_index],
            fps,
            clamp_cuts,
        )
        source_parquet_path = splitter.get_episode_data_path(source_root, source_info, source_episode_index)

        segment_video_stats: dict[tuple[int, str], dict[str, Any]] = {}
        for video_key in video_keys:
            src_video = splitter.get_episode_video_path(source_root, source_info, source_episode_index, video_key)
            segment_paths = []
            for offset, segment in enumerate(segments):
                target_episode_index = new_episode_index + offset
                dst_video = splitter.get_episode_video_path(output_root, source_info, target_episode_index, video_key)
                segment_paths.append((segment, dst_video))
            stats_list = splitter.write_video_segments(
                src_video,
                segment_paths,
                fps,
                codec,
                max_video_stat_samples,
            )
            for offset, stats in enumerate(stats_list):
                segment_video_stats[(offset, video_key)] = stats

        for offset, segment in enumerate(segments):
            task_index = ensure_task(segment.task)
            target_episode_index = new_episode_index + offset
            segment_length = segment.end - segment.start
            data = splitter.slice_episode_data(
                source_parquet_path,
                segment,
                target_episode_index,
                task_index,
                global_index,
                fps,
            )
            scale_gripper_columns(data, features)

            stats = splitter.compute_episode_stats(splitter.stats_arrays(data, features), features)
            for video_key in video_keys:
                stats[video_key] = segment_video_stats[(offset, video_key)]

            out_data_path = output_root / source_info["data_path"].format(
                episode_chunk=target_episode_index // chunks_size,
                episode_index=target_episode_index,
            )
            splitter.write_episode_parquet(out_data_path, data, features)

            episode_rows.append(
                {"episode_index": target_episode_index, "tasks": [segment.task], "length": segment_length}
            )
            episode_stats_rows.append({"episode_index": target_episode_index, "stats": stats})
            global_index += segment_length

        new_episode_index += len(segments)

    output_info = splitter.make_output_info(
        source_info,
        total_episodes=len(episode_rows),
        total_frames=global_index,
        total_tasks=len(task_rows),
        total_videos=len(episode_rows) * len(video_keys),
    )
    splitter.write_json(output_root / "meta" / "info.json", output_info)
    splitter.write_jsonl(output_root / "meta" / "tasks.jsonl", task_rows)
    splitter.write_jsonl(output_root / "meta" / "episodes.jsonl", episode_rows)
    splitter.write_jsonl(output_root / "meta" / "episodes_stats.jsonl", episode_stats_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--plan-output", type=Path, default=DEFAULT_PLAN_OUT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--codec", default="libx264")
    parser.add_argument("--max-video-stat-samples", type=int, default=10)
    parser.add_argument("--clamp-cuts", action="store_true")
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

    plan = build_second_cut_plan(args.table, args.prompt)
    args.plan_output.parent.mkdir(parents=True, exist_ok=True)
    args.plan_output.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote temporary plan with {len(plan['episodes'])} T2-1 episode(s) to {args.plan_output}")

    convert_dataset(
        args.source_root,
        tmp_root,
        plan,
        codec=args.codec,
        max_video_stat_samples=args.max_video_stat_samples,
        clamp_cuts=args.clamp_cuts,
    )
    tmp_root.rename(args.output_root)
    print(f"Wrote split dataset to {args.output_root}")


if __name__ == "__main__":
    main()
