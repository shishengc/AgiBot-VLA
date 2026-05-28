"""Compute Go1 LeRobot normalization stats without decoding videos."""

from __future__ import annotations

import pathlib

import numpy as np
import pyarrow.parquet as pq
import tqdm
import tyro

import openpi.shared.normalize as normalize
import openpi.training.config as _config


def _pad_to_dim(array: np.ndarray, dim: int) -> np.ndarray:
    if array.shape[-1] > dim:
        raise ValueError(f"Cannot pad shape {array.shape} to smaller dim {dim}.")
    if array.shape[-1] == dim:
        return array.astype(np.float32, copy=True)
    padded = np.zeros((*array.shape[:-1], dim), dtype=np.float32)
    padded[..., : array.shape[-1]] = array
    return padded


def _read_vector_column(path: pathlib.Path, column: str) -> np.ndarray:
    table = pq.read_table(path, columns=[column])
    return np.asarray(table[column].to_pylist(), dtype=np.float32)


def main(config_name: str = "pi05_go1_lora_finetune", max_frames: int | None = None) -> None:
    config = _config.get_config(config_name)
    data_config_factory = config.data
    data_config = data_config_factory.create(config.assets_dirs, config.model)

    if data_config.repo_id is None or isinstance(data_config.repo_id, list):
        raise ValueError("This fast stats script expects a single local LeRobot repo_id.")

    repo = pathlib.Path(data_config.repo_id)
    parquet_paths = sorted((repo / "data").glob("chunk-*/episode_*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No episode parquet files found under {repo / 'data'}.")

    state_mask = np.asarray(data_config_factory.state_mask, dtype=bool)
    delta_action_mask = np.asarray(data_config_factory.delta_action_mask, dtype=bool)
    action_dim = config.model.action_dim
    horizon = config.model.action_horizon

    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()

    processed = 0
    for path in tqdm.tqdm(parquet_paths, desc="Computing Go1 stats"):
        state = _read_vector_column(path, "observation.state")
        action = _read_vector_column(path, "action")
        if len(state) != len(action):
            raise ValueError(f"state/action length mismatch in {path}: {len(state)} != {len(action)}")

        if max_frames is not None:
            remaining = max_frames - processed
            if remaining <= 0:
                break
            state = state[:remaining]
            action = action[:remaining]

        state_padded = _pad_to_dim(state, action_dim)
        state_padded[..., state_mask] = 0

        frame_indices = np.arange(len(action))[:, None] + np.arange(horizon)[None, :]
        frame_indices = np.minimum(frame_indices, len(action) - 1)
        action_seq = _pad_to_dim(action[frame_indices], action_dim)
        action_seq[..., : delta_action_mask.shape[-1]] -= np.expand_dims(
            np.where(delta_action_mask, state_padded[..., : delta_action_mask.shape[-1]], 0), axis=-2
        )

        state_stats.update(state_padded.reshape(-1, state_padded.shape[-1]))
        action_stats.update(action_seq.reshape(-1, action_seq.shape[-1]))
        processed += len(state)

    norm_stats = {
        "state": state_stats.get_statistics(),
        "actions": action_stats.get_statistics(),
    }

    if isinstance(data_config.asset_id, list):
        output_path = config.assets_dirs
    else:
        output_path = config.assets_dirs / data_config.asset_id if data_config.asset_id else config.assets_dirs

    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)
    print(f"Processed frames: {processed}")


if __name__ == "__main__":
    tyro.cli(main)
