#!/usr/bin/env python3
"""Generate a far-CCTV dataset: many episodes of scripts.generate_far_cctv_episode.

Each episode runs in its own subprocess, because a second gym.make in one
process can crash the pyglet / EGL context. A thread pool keeps `--workers`
subprocesses busy. Finished episodes (report.json present) are skipped, so the
command can be run again after an interruption.

Layout:
    <root>/train/<0000..>/        episode seeds: seed_base + index
    <root>/validation/<0000..>/   episode seeds: seed_base + 1_000_000 + index
    <root>/_logs/<split>_<index>.log
    <root>/manifest.json          written at the end: settings and episode list

Usage:
    MINIWORLD_HEADLESS=1 .venv/bin/python -m scripts.generate_far_cctv_dataset \
        --root /workspace/wj/Miniworld-static-eye/out/far_cctv_walk_1k \
        --num-train 900 --num-validation 100 --workers 48
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

VALIDATION_SEED_OFFSET = 1_000_000


def run_episode(root: Path, split: str, index: int, seed: int, extra: list, threads: int) -> dict:
    """Run one episode subprocess. Returns {split, index, seed, ok, seconds}."""
    out = root / split / f"{index:04d}"
    if (out / "report.json").exists():
        return dict(split=split, index=index, seed=seed, ok=True, skipped=True, seconds=0.0)
    if out.exists():                      # partial output from an interrupted run
        for p in sorted(out.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
    env = dict(os.environ, MINIWORLD_HEADLESS="1", LP_NUM_THREADS=str(threads))
    log = root / "_logs" / f"{split}_{index:04d}.log"
    started = time.monotonic()
    with open(log, "w") as fh:
        code = subprocess.call(
            [sys.executable, "-m", "scripts.generate_far_cctv_episode",
             "--output", str(out), "--seed", str(seed), *extra],
            stdout=fh, stderr=subprocess.STDOUT, env=env)
    return dict(split=split, index=index, seed=seed, ok=code == 0 and (out / "report.json").exists(),
                skipped=False, seconds=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--num-train", type=int, default=900)
    parser.add_argument("--num-validation", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--threads-per-worker", type=int, default=2, help="llvmpipe threads")
    parser.add_argument("extra", nargs="*", help="arguments passed to every episode (after --)")
    args = parser.parse_args()

    (args.root / "_logs").mkdir(parents=True, exist_ok=True)
    jobs = [("train", i, args.seed_base + i) for i in range(args.num_train)]
    jobs += [("validation", i, args.seed_base + VALIDATION_SEED_OFFSET + i) for i in range(args.num_validation)]
    for split in ("train", "validation"):
        (args.root / split).mkdir(exist_ok=True)

    started, results = time.monotonic(), []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_episode, args.root, s, i, seed, args.extra, args.threads_per_worker)
                   for s, i, seed in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            if not r["ok"]:
                print(f"FAILED {r['split']}/{r['index']:04d} seed={r['seed']}", flush=True)
            if n % 25 == 0 or n == len(jobs):
                print(f"PROGRESS {n}/{len(jobs)} failed={sum(not x['ok'] for x in results)} "
                      f"elapsed={time.monotonic() - started:.0f}s", flush=True)

    results.sort(key=lambda r: (r["split"], r["index"]))
    manifest = dict(root=str(args.root), generator="scripts.generate_far_cctv_episode",
                    extra_args=args.extra, seed_base=args.seed_base,
                    validation_seed_offset=VALIDATION_SEED_OFFSET,
                    num_train=args.num_train, num_validation=args.num_validation,
                    failed=[r for r in results if not r["ok"]],
                    episodes=[dict(split=r["split"], index=r["index"], seed=r["seed"]) for r in results if r["ok"]])
    (args.root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"DONE ok={len(manifest['episodes'])} failed={len(manifest['failed'])}", flush=True)
    return 0 if not manifest["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
