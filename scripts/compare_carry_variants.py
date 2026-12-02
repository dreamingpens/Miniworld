#!/usr/bin/env python3
"""Compare carry-height variants made by generate_pickplace_carry_variant.py.

Inputs : out/carry_height_compare/<variant>/<seed>/   (variants: legacy, y1.1, y1.6)
Outputs: out/carry_height_compare/compare/
    metrics.json                   numbers below
    seed_<seed>_frames.png         before/pickup/carry/drop frames, one row per variant
    seed_<seed>_side_by_side.mp4   holder agent view + CCTV, variants side by side

Metrics
-------
For a video V (T, H, W, 3) in [0, 255] and a frame index t:
    change(t) = fraction of pixels p where max_c |V[t, p, c] - V[t-1, p, c]| > 25
The holder agent's stream gives
    event_change   = mean change(t) over its pickup and drop frames
    motion_change  = mean change(t) over frames where it moves/turns (no event)
    event_ratio    = event_change / motion_change   (bigger: event easier to see)
For the CCTV streams we use the same change() on all 4 corner cameras.

"held vs not held" image gap:
    For each variant v and the legacy run L (same actions):
    gap_v = mean over agents and frames with carrying of |V_v - V_L| > 25 fraction
    and the same on frames without carrying (must be 0: only the box moves).
"""

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path("out/carry_height_compare")
ORIGINAL = Path("out/pickplace_5k_500/validation")
VARIANTS = ["legacy", "y1.1", "y1.6"]
LABELS = {"legacy": "legacy (base y=0.5)", "y1.1": "base y=1.1", "y1.6": "base y=1.6"}
SEEDS = {3610000: "0/0000", 3610100: "0/0001", 3610200: "0/0002"}
CORNERS = ["xmax_zmax", "xmax_zmin", "xmin_zmax", "xmin_zmin"]
THRESH = 25


def load(path):
    """Decode a full mp4 into a uint8 array of shape (T, H, W, 3).

    The single-thread ffmpeg flags match generate_pickplace_episode.py. Without
    them, decoding after torch.load raised MemoryError on this machine.
    """
    with imageio.get_reader(str(path), format="FFMPEG", input_params=["-threads", "1"],
                            output_params=["-threads", "1"]) as reader:
        return np.stack([np.array(f) for f in reader])


def changed(a, b):
    """Fraction of pixels whose max channel abs difference is above THRESH.

    a, b: (..., H, W, 3) uint8 arrays with the same shape.
    Returns an array with the leading dims of a (per-frame fractions).
    """
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1)
    return (d > THRESH).mean(axis=(-2, -1))


def seed_metrics(seed):
    out = {}
    # --- Actions and carry labels for each variant
    acts = {v: torch.load(ROOT / v / str(seed) / "multi_actions.pt", weights_only=False) for v in VARIANTS}
    orig = torch.load(ORIGINAL / SEEDS[seed] / "multi_actions.pt", weights_only=False)
    out["actions_equal_across_variants"] = all(torch.equal(acts[v]["actions"], acts["legacy"]["actions"]) for v in VARIANTS)
    out["legacy_actions_equal_original"] = bool(torch.equal(acts["legacy"]["actions"], orig["actions"]))
    carrying = acts["legacy"]["carrying_ids"].numpy() >= 0           # (T, 4) bool
    actions = acts["legacy"]["actions"].numpy()                      # (T, 4)
    report = json.loads((ROOT / "legacy" / str(seed) / "report.json").read_text())
    tr = report["transfers"][0]
    holder = tr["agent_id"]

    # --- Legacy rerun vs the original dataset episode (frame check)
    a_new = load(ROOT / "legacy" / str(seed) / f"multi_agent_{holder}_rgb.mp4")
    a_old = load(ORIGINAL / SEEDS[seed] / f"multi_agent_{holder}_rgb.mp4")
    out["legacy_vs_original_agent_changed_frac_max"] = float(changed(a_new, a_old).max())

    # --- Per-variant metrics
    for v in VARIANTS:
        m = {}
        agent = [load(ROOT / v / str(seed) / f"multi_agent_{i}_rgb.mp4") for i in range(4)]
        cctv = [load(ROOT / v / str(seed) / f"multi_corner_{c}.mp4") for c in CORNERS]

        # Block 1: event vs normal-motion change for every agent, all its own events.
        ev, mo = [], []
        for i in range(4):
            c = changed(agent[i][1:], agent[i][:-1])                 # change(t) for t=1..T-1
            flips = carrying[1:, i] != carrying[:-1, i]              # pickup or drop at t
            moving = np.isin(actions[:-1, i], [0, 1, 2, 3]) & ~flips  # action t-1 moved/turned
            ev += list(c[flips]); mo += list(c[moving])
        m["agent_event_change"] = float(np.mean(ev))
        m["agent_motion_change"] = float(np.mean(mo))
        m["agent_event_ratio"] = m["agent_event_change"] / m["agent_motion_change"]

        # Block 2: CCTV change at any pickup/drop frame vs frames with no event.
        cc = np.mean([changed(x[1:], x[:-1]) for x in cctv], axis=0)  # (T-1,)
        any_flip = (carrying[1:] != carrying[:-1]).any(1)
        m["cctv_event_change"] = float(cc[any_flip].mean())
        m["cctv_noevent_change"] = float(cc[~any_flip].mean())

        # Block 3: image gap vs legacy (same actions), split by carry state.
        if v != "legacy":
            leg = [load(ROOT / "legacy" / str(seed) / f"multi_agent_{i}_rgb.mp4") for i in range(4)]
            g = np.stack([changed(agent[i], leg[i]) for i in range(4)], 1)  # (T, 4)
            m["agent_gap_vs_legacy_when_carrying"] = float(g[carrying].mean())
            m["agent_gap_vs_legacy_when_not_carrying"] = float(g[~carrying].mean())
        out[v] = m
    return out, tr, holder


def frame_sheet(seed, tr, holder):
    """Rows: variants. Cols: before/pickup/carry/drop for holder view + CCTV xmin_zmin."""
    p, d = tr["pickup_frame"], tr["drop_frame"]
    cols = [("before", p - 1), ("pickup", p), ("carry", (p + d) // 2), ("drop", d)]
    tile, cctv_w, head = 256, 256, 24
    sheet = Image.new("RGB", (len(cols) * (tile + cctv_w), len(VARIANTS) * (tile + head)), (24, 27, 32))
    draw = ImageDraw.Draw(sheet)
    for r, v in enumerate(VARIANTS):
        a = load(ROOT / v / str(seed) / f"multi_agent_{holder}_rgb.mp4")
        c = load(ROOT / v / str(seed) / "multi_corner_xmin_zmin.mp4")
        for k, (lab, t) in enumerate(cols):
            x, y = k * (tile + cctv_w), r * (tile + head)
            sheet.paste(Image.fromarray(a[t]).resize((tile, tile), Image.Resampling.NEAREST), (x, y + head))
            sheet.paste(Image.fromarray(c[t]).resize((cctv_w, tile)), (x + tile, y + head))
            draw.text((x + 4, y + 5), f"{LABELS[v]} | {lab} t={t} | agent {holder} + CCTV", fill="white")
    path = ROOT / "compare" / f"seed_{seed}_frames.png"
    sheet.save(path)
    return path


def side_by_side(seed, holder):
    """Video: per variant column = holder agent view (256) over CCTV (256)."""
    frames = []
    streams = {v: (load(ROOT / v / str(seed) / f"multi_agent_{holder}_rgb.mp4"),
                   load(ROOT / v / str(seed) / "multi_corner_xmin_zmin.mp4")) for v in VARIANTS}
    carry = torch.load(ROOT / "legacy" / str(seed) / "multi_actions.pt", weights_only=False)["carrying_ids"][:, holder]
    for t in range(120):
        img = Image.new("RGB", (len(VARIANTS) * 256, 24 + 512), (24, 27, 32))
        draw = ImageDraw.Draw(img)
        for k, v in enumerate(VARIANTS):
            a, c = streams[v]
            img.paste(Image.fromarray(a[t]).resize((256, 256), Image.Resampling.NEAREST), (k * 256, 24))
            img.paste(Image.fromarray(c[t]).resize((256, 256)), (k * 256, 280))
            held = "HOLD" if int(carry[t]) >= 0 else "free"
            draw.text((k * 256 + 4, 5), f"{LABELS[v]} t={t} {held}", fill="white")
        frames.append(np.asarray(img))
    path = ROOT / "compare" / f"seed_{seed}_side_by_side.mp4"
    imageio.mimwrite(str(path), frames, fps=15, codec="libx264", pixelformat="yuv420p", bitrate="8M")
    return path


def main():
    (ROOT / "compare").mkdir(exist_ok=True)
    metrics = {}
    for seed in SEEDS:
        m, tr, holder = seed_metrics(seed)
        m["sheet"] = str(frame_sheet(seed, tr, holder))
        m["video"] = str(side_by_side(seed, holder))
        metrics[seed] = m
        print(seed, json.dumps(m, indent=1))
    (ROOT / "compare" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
