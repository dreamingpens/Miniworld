#!/usr/bin/env python3
"""Find and optionally quarantine MiniWorld episodes whose agents leave the room."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--room-min", type=float, default=0.0)
    parser.add_argument("--room-max", type=float, default=16.0)
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    parser.add_argument(
        "--quarantine-dir",
        type=Path,
        help="Move invalid episode directories here, preserving split/block/item paths.",
    )
    parser.add_argument(
        "--update-metadata",
        action="store_true",
        help="Filter metadata/<split>.pt after quarantining; saves a timestamped backup.",
    )
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument(
        "--fail-on-invalid",
        action="store_true",
        help="Exit nonzero when invalid episodes or unreadable metadata are found.",
    )
    return parser.parse_args()


def inspect_episode(actions_path: Path, room_min: float, room_max: float) -> dict:
    data = torch.load(actions_path, map_location="cpu", weights_only=False)
    if "multi_agent_pos" not in data:
        raise KeyError("multi_agent_pos is missing")
    positions = torch.as_tensor(data["multi_agent_pos"], dtype=torch.float32)
    if positions.ndim != 3 or positions.shape[-1] < 3:
        raise ValueError(f"unexpected multi_agent_pos shape {tuple(positions.shape)}")

    xz = positions[..., (0, 2)]
    nonfinite = ~torch.isfinite(xz).all(dim=-1)
    outside = ((xz < room_min) | (xz > room_max)).any(dim=-1)
    invalid = nonfinite | outside
    hits = invalid.nonzero(as_tuple=False)
    if not len(hits):
        return {"invalid": False}

    first_frame, first_agent = (int(value) for value in hits[0])
    finite_values = xz[torch.isfinite(xz)]
    return {
        "invalid": True,
        "first_invalid_frame": first_frame,
        "first_invalid_agent": first_agent,
        "invalid_frames": int(invalid.any(dim=1).sum()),
        "invalid_agents": [int(value) for value in invalid.any(dim=0).nonzero().flatten()],
        "min_coordinate": float(finite_values.min()) if len(finite_values) else math.nan,
        "max_coordinate": float(finite_values.max()) if len(finite_values) else math.nan,
        "has_nonfinite": bool(nonfinite.any()),
    }


def filter_metadata(dataset_root: Path, split: str, invalid_ids: set[str], stamp: str) -> dict | None:
    path = dataset_root / "metadata" / f"{split}.pt"
    if not path.exists():
        return None
    metadata = torch.load(path, map_location="cpu", weights_only=False)
    episodes = metadata.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError(f"{path}: expected a list in metadata['episodes']")

    kept = [episode for episode in episodes if episode.get("id") not in invalid_ids]
    backup = path.with_name(f"{path.stem}.before_bounds_filter_{stamp}{path.suffix}")
    shutil.copy2(path, backup)
    metadata["episodes"] = kept
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(metadata, temp)
    os.replace(temp, path)
    return {"path": str(path), "backup": str(backup), "before": len(episodes), "after": len(kept)}


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve()
    if args.update_metadata and args.quarantine_dir is None:
        raise SystemExit("--update-metadata requires --quarantine-dir")
    if args.room_min >= args.room_max:
        raise SystemExit("--room-min must be smaller than --room-max")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_dir = (args.report_dir or root / "validation_reports").resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    quarantine = args.quarantine_dir.resolve() if args.quarantine_dir else None

    records: list[dict] = []
    errors: list[dict] = []
    totals = Counter()
    invalid_ids_by_split: dict[str, set[str]] = {split: set() for split in args.splits}

    for split in args.splits:
        split_root = root / split
        paths = sorted(split_root.glob("*/*/multi_actions.pt"))
        totals[f"{split}_total"] = len(paths)
        for actions_path in paths:
            episode_dir = actions_path.parent
            episode_id = episode_dir.relative_to(root).as_posix()
            try:
                result = inspect_episode(actions_path, args.room_min, args.room_max)
            except Exception as exc:
                errors.append({"episode_id": episode_id, "error": f"{type(exc).__name__}: {exc}"})
                continue
            if not result["invalid"]:
                continue
            result.update({"episode_id": episode_id, "source": str(episode_dir)})
            records.append(result)
            invalid_ids_by_split[split].add(episode_id)
            totals[f"{split}_invalid"] += 1

    metadata_updates = []
    if quarantine is not None:
        for record in records:
            source = Path(record["source"])
            destination = quarantine / record["episode_id"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(f"quarantine destination already exists: {destination}")
            shutil.move(str(source), str(destination))
            record["quarantine_destination"] = str(destination)
        if args.update_metadata:
            for split in args.splits:
                update = filter_metadata(root, split, invalid_ids_by_split[split], stamp)
                if update:
                    metadata_updates.append(update)

    csv_path = report_dir / f"agent_bounds_{stamp}.csv"
    fields = [
        "episode_id", "first_invalid_frame", "first_invalid_agent", "invalid_frames",
        "invalid_agents", "min_coordinate", "max_coordinate", "has_nonfinite", "source",
        "quarantine_destination",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    stale_caches = []
    webdataset_root = root / "webdataset"
    if records and webdataset_root.exists():
        stale_caches = [str(path) for path in sorted(webdataset_root.iterdir())]
    summary = {
        "created_at": stamp,
        "dataset_root": str(root),
        "bounds": [args.room_min, args.room_max],
        "quarantine_dir": str(quarantine) if quarantine else None,
        "counts": dict(totals),
        "invalid_total": len(records),
        "errors": errors,
        "metadata_updates": metadata_updates,
        "stale_derived_caches": stale_caches,
        "csv_report": str(csv_path),
    }
    json_path = report_dir / f"agent_bounds_{stamp}.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if args.fail_on_invalid and (records or errors):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
