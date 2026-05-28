#!/usr/bin/env python3
"""Extract a single-task subset from a LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

import split_lerobot_episodes as splitter


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def rewrite_episode_data(
    parquet_path: Path,
    new_episode_index: int,
    new_task_index: int,
    global_index: int,
) -> dict[str, Any]:
    table = pq.read_table(parquet_path)
    data = table.to_pydict()
    length = table.num_rows
    data["episode_index"] = np.full(length, new_episode_index, dtype=np.int64).tolist()
    data["index"] = np.arange(global_index, global_index + length, dtype=np.int64).tolist()
    data["task_index"] = np.full(length, new_task_index, dtype=np.int64).tolist()
    return data


def extract_task_subset(source_root: Path, output_root: Path, task: str, overwrite: bool) -> None:
    tmp_root = output_root.with_name(f"{output_root.name}.tmp")
    if output_root.exists() or tmp_root.exists():
        if not overwrite:
            raise FileExistsError(f"{output_root} or {tmp_root} already exists; pass --overwrite to replace.")
        shutil.rmtree(output_root, ignore_errors=True)
        shutil.rmtree(tmp_root, ignore_errors=True)

    info = splitter.read_json(source_root / "meta/info.json")
    features = splitter.normalize_features(info["features"])
    chunks_size = int(info["chunks_size"])
    video_keys = [key for key, feature in features.items() if feature["dtype"] == "video"]
    episodes = splitter.read_jsonl(source_root / "meta/episodes.jsonl")
    old_stats = {row["episode_index"]: row["stats"] for row in splitter.read_jsonl(source_root / "meta/episodes_stats.jsonl")}

    selected = [row for row in episodes if row.get("tasks") == [task]]
    if not selected:
        raise ValueError(f"No episodes found for task: {task!r}")

    task_rows = [{"task_index": 0, "task": task}]
    episode_rows: list[dict[str, Any]] = []
    episode_stats_rows: list[dict[str, Any]] = []
    global_index = 0

    for new_episode_index, old_episode in enumerate(selected):
        old_episode_index = int(old_episode["episode_index"])
        source_parquet = splitter.get_episode_data_path(source_root, info, old_episode_index)
        data = rewrite_episode_data(source_parquet, new_episode_index, 0, global_index)
        length = len(data["timestamp"])
        if length != int(old_episode["length"]):
            raise ValueError(
                f"Length mismatch for episode {old_episode_index}: parquet={length}, meta={old_episode['length']}"
            )

        stats = splitter.compute_episode_stats(splitter.stats_arrays(data, features), features)
        for video_key in video_keys:
            source_video = splitter.get_episode_video_path(source_root, info, old_episode_index, video_key)
            target_video = tmp_root / info["video_path"].format(
                episode_chunk=new_episode_index // chunks_size,
                episode_index=new_episode_index,
                video_key=video_key,
            )
            link_or_copy(source_video, target_video)
            stats[video_key] = old_stats[old_episode_index][video_key]

        target_parquet = tmp_root / info["data_path"].format(
            episode_chunk=new_episode_index // chunks_size,
            episode_index=new_episode_index,
        )
        splitter.write_episode_parquet(target_parquet, data, features)

        episode_rows.append({"episode_index": new_episode_index, "tasks": [task], "length": length})
        episode_stats_rows.append({"episode_index": new_episode_index, "stats": stats})
        global_index += length

    output_info = json.loads(json.dumps(info))
    output_info["total_episodes"] = len(episode_rows)
    output_info["total_frames"] = global_index
    output_info["total_tasks"] = 1
    output_info["total_videos"] = len(episode_rows) * len(video_keys)
    output_info["total_chunks"] = (len(episode_rows) + chunks_size - 1) // chunks_size if episode_rows else 0
    output_info["splits"] = {"train": f"0:{len(episode_rows)}"}

    splitter.write_json(tmp_root / "meta/info.json", output_info)
    splitter.write_jsonl(tmp_root / "meta/tasks.jsonl", task_rows)
    splitter.write_jsonl(tmp_root / "meta/episodes.jsonl", episode_rows)
    splitter.write_jsonl(tmp_root / "meta/episodes_stats.jsonl", episode_stats_rows)
    tmp_root.rename(output_root)
    print(f"Wrote {len(episode_rows)} episode(s) for {task!r} to {output_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extract_task_subset(args.source_root, args.output_root, args.task, args.overwrite)


if __name__ == "__main__":
    main()
