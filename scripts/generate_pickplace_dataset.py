#!/usr/bin/env python3
"""Build a resumable, success-filtered four-agent pickup/carry/drop dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time


SOURCE_FILES = [
    "scripts/generate_pickplace_dataset.py", "scripts/generate_pickplace_episode.py",
    "scripts/generate_videos.py", "scripts/build_static_dataset_metadata.py",
    "miniworld/miniworld.py", "miniworld/entity.py", "miniworld/params.py",
    "miniworld/envs/moving_blockworld.py",
]
BASE_SEEDS = {"train": 2610000, "validation": 3610000}
ACTIVE_CHILDREN = set()
CHILD_LOCK = threading.Lock()
STOP_REQUESTED = threading.Event()


def check_sources(args, include_assets=False):
    expected = dict(args.source_hashes)
    if include_assets:
        expected.update(args.asset_hashes)
    for name, digest in expected.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"source/asset changed during generation: {name}")


def request_stop(signum, frame):
    STOP_REQUESTED.set()
    # Each worker inherits the flock FD. Even SIGKILL of the coordinator cannot
    # allow a new writer until surviving workers have exited.
    with CHILD_LOCK:
        children = list(ACTIVE_CHILDREN)
    for child in children:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def now():
    return datetime.now(timezone.utc).isoformat()


def valid_report(folder, min_transfers):
    report = json.loads((folder / "report.json").read_text())
    if not (report["status"] == "complete" and report["num_frames"] == 120
            and report["num_completed_transfers"] >= min_transfers
            and report["validation"]["passed"] and report["validation"]["object_cylinders_in_bounds"]
            and len(report["video_checks"]) == 8
            and all(v["passed"] and v["reference_frames_compared"] == 4
                    for v in report["video_checks"].values())):
        raise RuntimeError(f"incomplete or invalid report: {folder}")
    required = list(report["video_checks"]) + ["multi_actions.pt", "multi_object_states.pt",
                                              "multi_map_2d.png", "scene.json"]
    if any(not (folder / name).is_file() or (folder / name).stat().st_size == 0 for name in required):
        raise RuntimeError(f"missing episode files: {folder}")
    return report


def run_worker(command, log_path, env, timeout, lock_fd):
    with log_path.open("w") as log:
        with CHILD_LOCK:
            if STOP_REQUESTED.is_set():
                raise RuntimeError("generation stop requested")
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True, pass_fds=(lock_fd,))
            ACTIVE_CHILDREN.add(child)
        try:
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise RuntimeError(f"episode exceeded {timeout}s; inspect {log_path}")
        finally:
            with CHILD_LOCK:
                ACTIVE_CHILDREN.discard(child)


def generate_one(args, split, index, env):
    final = args.output / split / str(index // 100) / f"{index % 100:04d}"
    base_seed = BASE_SEEDS[split] + index * 100
    if final.exists():
        report = valid_report(final, args.min_transfers)
        if not base_seed <= report["seed"] < base_seed + args.max_attempts:
            raise RuntimeError(f"unexpected seed in existing episode: {final}")
        return split, index, report, True
    final.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(args.max_attempts):
        if STOP_REQUESTED.is_set():
            raise RuntimeError("generation stop requested")
        check_sources(args)
        seed = base_seed + attempt
        name = f"{split}_{index:04d}_attempt{attempt:02d}"
        stage = args.output / "_staging" / name
        rejection = args.output / "_rejections" / f"{name}.json"
        log_path = args.output / "_logs" / f"{name}.log"
        if rejection.exists():
            continue
        if stage.exists():
            if (stage / "report.json").exists():
                try:
                    report = valid_report(stage, args.min_transfers)
                except (ValueError, KeyError, RuntimeError):
                    report = None
                if report is not None:
                    if report["seed"] != seed:
                        raise RuntimeError(f"staging seed mismatch: {stage}")
                    os.rename(stage, final)
                    return split, index, report, True
            # Preserve interrupted work for diagnosis, outside the dataset splits.
            archive = args.output / "_interrupted" / f"{name}_{time.time_ns()}"
            os.rename(stage, archive)
        command = [sys.executable, "-m", "scripts.generate_pickplace_episode",
                   "--output", str(stage), "--seed", str(seed),
                   "--min-transfers", str(args.min_transfers)]
        code = run_worker(command, log_path, env, args.episode_timeout, args.lock_fd)
        check_sources(args)
        if code == 2:
            reason = json.loads((stage / "rejection.json").read_text())
            reason.update(split=split, index=index, attempt=attempt, log=str(log_path.relative_to(args.output)))
            write_json(rejection, reason)
            shutil.rmtree(stage)  # Only this attempt's failed, unpublished output.
            continue
        if code != 0:
            raise RuntimeError(f"worker exit {code}: {log_path}")
        report = valid_report(stage, args.min_transfers)
        os.rename(stage, final)
        return split, index, report, False
    raise RuntimeError(f"{split}/{index}: no accepted rollout in {args.max_attempts} attempts")


def finalize(args, manifest):
    import torch
    from scripts.build_static_dataset_metadata import build_split

    check_sources(args, include_assets=True)
    summary = {"status": "complete", "completed_at": now(), "dataset_root": str(args.output),
               "source_hashes": manifest["source_sha256"], "splits": {}}
    all_seeds = set()
    for split, count in [("train", args.train), ("validation", args.validation)]:
        metadata = build_split(args.output, split, count)
        minimum = None
        total_transfers = 0
        worst_pixel_error = 0.0
        for episode in metadata["episodes"]:
            folder = args.output / episode["id"]
            report = valid_report(folder, args.min_transfers)
            if report["seed"] in all_seeds:
                raise RuntimeError(f"duplicate seed: {report['seed']}")
            all_seeds.add(report["seed"])
            n = report["num_completed_transfers"]
            minimum = n if minimum is None else min(minimum, n)
            total_transfers += n
            worst_pixel_error = max(worst_pixel_error, max(
                v["max_reference_pixel_error"] for v in report["video_checks"].values()))
            episode.update(seed=report["seed"], num_completed_transfers=n,
                           report_path=f"{episode['id']}/report.json",
                           object_states_path=f"{episode['id']}/multi_object_states.pt",
                           scene_path=f"{episode['id']}/scene.json")
        metadata.update(task="pickup_carry_drop", min_completed_transfers=args.min_transfers,
                        manifest_path="manifest.json")
        destination = args.output / "metadata" / f"{split}.pt"
        temporary = destination.with_suffix(".pt.tmp")
        torch.save(metadata, temporary)
        os.replace(temporary, destination)
        summary["splits"][split] = dict(episodes=count, videos=count * 8,
                                        completed_transfers=total_transfers,
                                        min_transfers_per_episode=minimum,
                                        max_reference_pixel_error=worst_pixel_error)
    summary["rejected_attempts"] = len(list((args.output / "_rejections").glob("*.json")))
    summary["validation"] = dict(exact_split_counts=True, disjoint_seeds=True,
                                all_episodes_task_complete=True, all_videos_full_decode_passed=True,
                                video_reference_frames_compared=True)
    write_json(args.output / "dataset_summary.json", summary)
    return summary


def extend_completed_dataset(args, previous, manifest, sources):
    """Increase split sizes without changing episode generation or old outputs."""
    coordinator = "scripts/generate_pickplace_dataset.py"
    old_contract = {k: v for k, v in previous.items() if k not in ("train", "validation", "source_sha256")}
    new_contract = {k: v for k, v in manifest.items() if k not in ("train", "validation", "source_sha256")}
    old_sources = {k: v for k, v in previous["source_sha256"].items() if k != coordinator}
    new_sources = {k: v for k, v in manifest["source_sha256"].items() if k != coordinator}
    if old_contract != new_contract or old_sources != new_sources:
        raise RuntimeError("extension requires unchanged episode/environment code, assets, seeds, and settings")
    old_counts = {split: previous[split] for split in ("train", "validation")}
    new_counts = {split: manifest[split] for split in old_counts}
    if any(new_counts[s] < old_counts[s] for s in old_counts) or new_counts == old_counts:
        raise RuntimeError("extension must increase at least one split and must not shrink either split")
    history = args.output / "history" / f"train_{old_counts['train']}_validation_{old_counts['validation']}"
    summary_path = args.output / "dataset_summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("status") == "extending" and (history / "dataset_summary.json").exists():
        summary = json.loads((history / "dataset_summary.json").read_text())
    if summary.get("status") != "complete" or any(
        summary["splits"][s]["episodes"] != old_counts[s] for s in old_counts
    ):
        raise RuntimeError("extend only a completed dataset; resume unfinished generation first")
    # Check the exact old ID set before changing its manifest or indexes.
    for split, count in old_counts.items():
        expected = {args.output / split / str(i // 100) / f"{i % 100:04d}" for i in range(count)}
        actual = {p.parent for p in (args.output / split).glob("*/*/report.json")}
        if actual != expected:
            raise RuntimeError(f"{split}: existing episode IDs do not match the completed dataset")
        for index in range(count):
            folder = args.output / split / str(index // 100) / f"{index % 100:04d}"
            report = valid_report(folder, args.min_transfers)
            seed = BASE_SEEDS[split] + index * 100
            if not seed <= report["seed"] < seed + args.max_attempts:
                raise RuntimeError(f"unexpected seed in existing episode: {folder}")
    history.mkdir(parents=True, exist_ok=True)
    for name in ["manifest.json", "dataset_summary.json", "progress.json", "metadata/train.pt",
                 "metadata/validation.pt", f"provenance/{coordinator}"]:
        source, destination = args.output / name, history / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            continue
        if name == "dataset_summary.json":
            expected_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()
        else:
            expected_bytes = source.read_bytes()
        if destination.exists():
            saved = destination.read_bytes()
            if name == f"provenance/{coordinator}":
                matches = hashlib.sha256(saved).hexdigest() == previous["source_sha256"][coordinator]
            elif name.endswith(".json"):
                matches = json.loads(saved) == json.loads(expected_bytes)
            else:
                matches = saved == expected_bytes
            if not matches:
                raise RuntimeError(f"history backup mismatch: {destination}")
        else:
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(expected_bytes)
            os.replace(temporary, destination)
    write_json(history / "extension.json", dict(started_at=now(), previous_counts=old_counts,
                                               requested_counts=new_counts))
    # Keep the old indexes usable until all new episodes pass finalization, but
    # remove the stale 'complete' status from the root summary immediately.
    write_json(summary_path, dict(status="extending", previous_counts=old_counts,
                                 expected=new_counts, previous_summary=str((history / "dataset_summary.json").relative_to(args.output))))
    for name in sources:
        target = args.output / "provenance" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)
    write_json(args.output / "manifest.json", manifest)
    print(f"EXTEND preserved={old_counts} target={new_counts} history={history}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/pickplace_1k_100"))
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--validation", type=int, default=100)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--min-transfers", type=int, default=2)
    parser.add_argument("--episode-timeout", type=int, default=1800)
    parser.add_argument("--extend", action="store_true",
                        help="increase completed split counts; preserve existing episodes and archive prior metadata")
    args = parser.parse_args()
    # Each train seed slot occupies 100 seeds; 10,000 slots end immediately
    # before the fixed validation seed range starts.
    if not (0 < args.train <= 10000 and 0 < args.validation <= 10000 and args.workers > 0
            and 1 <= args.max_attempts <= 100 and args.min_transfers >= 2):
        parser.error("invalid counts, workers, attempt limit, or transfer minimum")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "generation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.lock_fd = lock.fileno()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    (args.output / "generation.pid").write_text(str(os.getpid()) + "\n")
    for name in ["_staging", "_rejections", "_logs", "_interrupted", "metadata", "provenance"]:
        (args.output / name).mkdir(exist_ok=True)
    repository = Path(__file__).resolve().parents[1]
    os.chdir(repository)
    sources = sorted(set(SOURCE_FILES) | {p.relative_to(repository).as_posix()
                                          for p in (repository / "miniworld").rglob("*.py")})
    assets = sorted(p for p in (repository / "miniworld").rglob("*")
                    if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".obj", ".mtl"))
    args.source_hashes = {name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources}
    args.asset_hashes = {p.relative_to(repository).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in assets}
    manifest = dict(schema_version=1, task="pickup_carry_drop", train=args.train,
                    validation=args.validation, min_completed_transfers=args.min_transfers,
                    seed_bases=BASE_SEEDS, seed_stride=100, max_attempts=args.max_attempts,
                    num_frames=120, fps=15, num_agents=4, num_fixed_views=4,
                    agent_resolution=[64, 64], fixed_resolution=[512, 512],
                    source_sha256=args.source_hashes, asset_sha256=args.asset_hashes)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            if not args.extend:
                raise RuntimeError("manifest/source mismatch; use --extend only for a compatible completed dataset")
            extend_completed_dataset(args, previous, manifest, sources)
    else:
        write_json(manifest_path, manifest)
        for name in sources:
            target = args.output / "provenance" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repository / name, target)
    env = dict(os.environ, MINIWORLD_HEADLESS="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="1")
    # Account for existing episodes first. Interleave the remaining work by
    # split-relative index, including when train/validation append at different IDs.
    jobs = []
    pending_by_split = {"train": [], "validation": []}
    for split, count in [("train", args.train), ("validation", args.validation)]:
        for index in range(count):
            folder = args.output / split / str(index // 100) / f"{index % 100:04d}"
            if folder.exists():
                jobs.append((split, index))
            else:
                pending_by_split[split].append(index)
    for offset in range(max(map(len, pending_by_split.values()))):
        for split, indices in pending_by_split.items():
            if offset < len(indices):
                jobs.append((split, indices[offset]))
    started = time.monotonic()
    done = {"train": 0, "validation": 0}
    reused = 0
    errors = []

    def progress(status):
        payload = dict(status=status, updated_at=now(), pid=os.getpid(), workers=args.workers,
                       expected=dict(train=args.train, validation=args.validation), completed=done.copy(),
                       reused=reused, generated_new=sum(done.values()) - reused,
                       elapsed_seconds=time.monotonic() - started, errors=errors.copy())
        write_json(args.output / "progress.json", payload)
        return payload

    progress("running")
    print(f"START {now()} episodes={len(jobs)} workers={args.workers} root={args.output}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate_one, args, split, index, env): (split, index) for split, index in jobs}
        for future in as_completed(futures):
            split, index = futures[future]
            if future.cancelled():
                continue
            try:
                _, _, report, cached = future.result()
                done[split] += 1
                reused += int(cached)
                print(f"ACCEPT {split}/{index:04d} seed={report['seed']} transfers={report['num_completed_transfers']} "
                      f"done={sum(done.values())}/{len(jobs)} elapsed={time.monotonic() - started:.1f}s", flush=True)
            except Exception as exc:
                errors.append(dict(split=split, index=index, error=str(exc)))
                print(f"ERROR {split}/{index:04d}: {exc}", flush=True)
                # Stop scheduling new episodes on unexpected errors. In-flight
                # jobs finish and publish valid output; a rerun resumes them.
                for pending in futures:
                    pending.cancel()
            progress("stopping_after_error" if errors else "running")
    if errors:
        progress("failed")
        raise SystemExit(1)
    try:
        summary = finalize(args, manifest)
    except Exception as exc:
        errors.append(dict(stage="finalize", error=str(exc)))
        progress("failed")
        raise
    progress("complete")
    print(json.dumps(summary, indent=2), flush=True)
    print("ALL DATASET EPISODES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
