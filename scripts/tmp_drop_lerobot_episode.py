#!/usr/bin/env python3
"""Drop one LeRobot episode and renumber the remaining dataset."""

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


def read_data_with_new_indices(
    parquet_path: Path,
    new_episode_index: int,
    global_index: int,
) -> dict[str, Any]:
    table = pq.read_table(parquet_path)
    data = table.to_pydict()
    length = table.num_rows
    data["episode_index"] = np.full(length, new_episode_index, dtype=np.int64).tolist()
    data["index"] = np.arange(global_index, global_index + length, dtype=np.int64).tolist()
    return data


def drop_episode(root: Path, drop_index: int, backup_root: Path | None) -> None:
    tmp_root = root.with_name(f"{root.name}.drop_tmp")
    if tmp_root.exists():
        raise FileExistsError(f"Temporary directory already exists: {tmp_root}")
    if backup_root is not None and backup_root.exists():
        raise FileExistsError(f"Backup directory already exists: {backup_root}")

    info = splitter.read_json(root / "meta/info.json")
    features = splitter.normalize_features(info["features"])
    chunks_size = int(info["chunks_size"])
    video_keys = [key for key, feature in features.items() if feature["dtype"] == "video"]
    episodes = splitter.read_jsonl(root / "meta/episodes.jsonl")
    old_stats = {row["episode_index"]: row["stats"] for row in splitter.read_jsonl(root / "meta/episodes_stats.jsonl")}

    if drop_index < 0 or drop_index >= len(episodes):
        raise IndexError(f"drop_index {drop_index} is outside 0..{len(episodes) - 1}")
    if episodes[drop_index]["episode_index"] != drop_index:
        raise ValueError("episodes.jsonl is not sequential; refusing to rewrite automatically.")

    task_rows = splitter.read_jsonl(root / "meta/tasks.jsonl")
    new_episode_rows: list[dict[str, Any]] = []
    new_episode_stats_rows: list[dict[str, Any]] = []
    global_index = 0

    for old_episode in episodes:
        old_index = int(old_episode["episode_index"])
        if old_index == drop_index:
            continue

        new_index = old_index if old_index < drop_index else old_index - 1
        old_parquet = splitter.get_episode_data_path(root, info, old_index)
        data = read_data_with_new_indices(old_parquet, new_index, global_index)
        length = len(data["timestamp"])
        if length != int(old_episode["length"]):
            raise ValueError(f"Length mismatch for episode {old_index}: parquet={length}, meta={old_episode['length']}")

        stats = splitter.compute_episode_stats(splitter.stats_arrays(data, features), features)
        for video_key in video_keys:
            old_video = splitter.get_episode_video_path(root, info, old_index, video_key)
            new_video = tmp_root / info["video_path"].format(
                episode_chunk=new_index // chunks_size,
                episode_index=new_index,
                video_key=video_key,
            )
            link_or_copy(old_video, new_video)
            stats[video_key] = old_stats[old_index][video_key]

        new_parquet = tmp_root / info["data_path"].format(
            episode_chunk=new_index // chunks_size,
            episode_index=new_index,
        )
        splitter.write_episode_parquet(new_parquet, data, features)
        new_episode_rows.append(
            {
                "episode_index": new_index,
                "tasks": old_episode["tasks"],
                "length": length,
            }
        )
        new_episode_stats_rows.append({"episode_index": new_index, "stats": stats})
        global_index += length

    out_info = json.loads(json.dumps(info))
    out_info["total_episodes"] = len(new_episode_rows)
    out_info["total_frames"] = global_index
    out_info["total_videos"] = len(new_episode_rows) * len(video_keys)
    out_info["total_chunks"] = (len(new_episode_rows) + chunks_size - 1) // chunks_size if new_episode_rows else 0
    out_info["splits"] = {"train": f"0:{len(new_episode_rows)}"}

    splitter.write_json(tmp_root / "meta/info.json", out_info)
    splitter.write_jsonl(tmp_root / "meta/tasks.jsonl", task_rows)
    splitter.write_jsonl(tmp_root / "meta/episodes.jsonl", new_episode_rows)
    splitter.write_jsonl(tmp_root / "meta/episodes_stats.jsonl", new_episode_stats_rows)

    if backup_root is None:
        shutil.rmtree(root)
    else:
        root.rename(backup_root)
    tmp_root.rename(root)
    print(f"Dropped episode {drop_index} from {root}")
    if backup_root is not None:
        print(f"Backup saved at {backup_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drop-index", type=int, required=True)
    parser.add_argument("--backup-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    drop_episode(args.root, args.drop_index, args.backup_root)


if __name__ == "__main__":
    main()
