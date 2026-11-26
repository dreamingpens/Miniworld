#!/usr/bin/env python3
"""Build deterministic metadata indexes for the static multi-agent dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

AGENT_NAMES = [f"multi_agent_{index}_rgb.mp4" for index in range(4)]
FIXED_NAMES = [
    "multi_corner_xmax_zmax.mp4",
    "multi_corner_xmax_zmin.mp4",
    "multi_corner_xmin_zmax.mp4",
    "multi_corner_xmin_zmin.mp4",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--expected-train", type=int)
    parser.add_argument("--expected-validation", type=int)
    return parser.parse_args()


def numeric_path_key(path: Path) -> tuple[int, int]:
    return int(path.parent.parent.name), int(path.parent.name)


def build_split(root: Path, split: str, expected: int | None) -> dict:
    action_paths = sorted(
        (root / split).glob("*/*/multi_actions.pt"), key=numeric_path_key
    )
    if expected is not None and len(action_paths) != expected:
        raise ValueError(f"{split}: expected {expected} episodes, found {len(action_paths)}")

    episodes = []
    for actions_path in action_paths:
        episode_dir = actions_path.parent
        payload = torch.load(actions_path, map_location="cpu", weights_only=False)
        actions = payload.get("actions")
        if not isinstance(actions, torch.Tensor) or tuple(actions.shape) != (120, 4):
            shape = tuple(actions.shape) if isinstance(actions, torch.Tensor) else None
            raise ValueError(f"{actions_path}: expected actions shape (120, 4), got {shape}")
        required = [episode_dir / name for name in AGENT_NAMES + FIXED_NAMES]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{episode_dir}: missing files: {', '.join(missing)}")
        episodes.append(
            {
                "id": episode_dir.relative_to(root).as_posix(),
                "actions_path": actions_path.relative_to(root).as_posix(),
                "agent_video_paths": [
                    (episode_dir / name).relative_to(root).as_posix()
                    for name in AGENT_NAMES
                ],
                "fixed_video_paths": [
                    (episode_dir / name).relative_to(root).as_posix()
                    for name in FIXED_NAMES
                ],
                "num_frames": 120,
                "num_agents": 4,
                "num_fixed_views": 4,
            }
        )
    return {
        "version": 1,
        "split": split,
        "action_alignment": "frame[t] + action[t] -> frame[t+1]",
        "num_agents": 4,
        "num_fixed_views": 4,
        "episodes": episodes,
    }


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve()
    metadata_dir = root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    expected = {
        "train": args.expected_train,
        "validation": args.expected_validation,
    }
    for split in ("train", "validation"):
        metadata = build_split(root, split, expected[split])
        destination = metadata_dir / f"{split}.pt"
        temporary = destination.with_suffix(".pt.tmp")
        torch.save(metadata, temporary)
        os.replace(temporary, destination)
        print(f"{split}: indexed {len(metadata['episodes'])} episodes -> {destination}")


if __name__ == "__main__":
    main()
