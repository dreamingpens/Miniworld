#!/usr/bin/env python3
"""Generate one far-CCTV episode: a large map, four one-sided CCTVs, agents that
walk away from the cameras with a stochastic heading and a growing speed.

Usage:
    MINIWORLD_HEADLESS=1 .venv/bin/python -m scripts.generate_far_cctv_episode \
        --output out/far_cctv_walk_sample/seed_0 --seed 0

Outputs in --output:
    multi_cctv_{k}.mp4          k = 0..3, 512 x 512 CCTV videos (15 fps)
    multi_agent_{i}_rgb.mp4     i = 0..3, 252 x 252 first-person videos
    frames/cctv_{k}_t{t}.png    full CCTV frames at a few time steps
    contact_sheet.png           4 CCTVs x 5 times, plus 4x crops around each agent
    multi_map_2d.png            top view with trajectories and CCTV positions
    states.pt                   per-frame agent pose / speed / accel / omega,
                                CCTV poses, per-agent bbox and mask areas
    report.json                 size statistics (fraction of the CCTV image)
"""

import argparse
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

# This import must precede MiniWorld imports so headless GL is configured first.
import scripts.generate_videos  # noqa: F401  (side effect: headless GL setup)

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from miniworld.envs.far_cctv_walk import CctvPose, StochasticForwardWalker, WalkerConfig
from miniworld.params import DEFAULT_PARAMS

FPS = 15
IMAGE = 512                       # CCTV image side (pixels)
AGENT_IMAGE = 252                 # agent first-person image side (pixels): the GAE frame size
SNAP_TIMES = (0, 30, 60, 90, 119)  # frames saved as PNG and in the contact sheet


# ============================================================ camera geometry
def project(pose: CctvPose, points: np.ndarray, size: int = IMAGE):
    """Pinhole projection that matches gluLookAt + gluPerspective.

    Args:
        pose   : CCTV pose (eye, target, fov_y in degrees).
        points : (N, 3) world points.
        size   : square image side in pixels.
    Returns:
        uv    : (N, 2) pixel coordinates, origin top-left, u right, v down.
        depth : (N,) distance along the optical axis (> 0 in front).
    """
    # 1. Camera basis: forward f, right s = f x up, true up u = s x f.
    f = pose.target - pose.eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, np.array([0.0, 1.0, 0.0]))
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)

    # 2. Points in camera coordinates.
    rel = points - pose.eye
    xc, yc, zc = rel @ s, rel @ u, rel @ f

    # 3. Perspective divide; focal length in pixels from the vertical FOV.
    focal = (size / 2) / math.tan(math.radians(pose.fov_y) / 2)
    uv = np.stack([size / 2 + focal * xc / zc, size / 2 - focal * yc / zc], axis=1)
    return uv, zc


def agent_box_corners(pos: np.ndarray, radius: float, height: float) -> np.ndarray:
    """(8, 3) corners of the axis-aligned box around an agent cylinder."""
    x, _, z = pos
    return np.array([[x + dx, y, z + dz] for dx in (-radius, radius)
                     for y in (0.0, height) for dz in (-radius, radius)])


def bbox_fraction(pose: CctvPose, pos: np.ndarray, radius: float, height: float):
    """Projected agent bounding box, clipped to the image.

    Returns:
        frac : bbox area / image area (0 when not visible).
        box  : (u0, v0, u1, v1) clipped pixel box.
    """
    uv, depth = project(pose, agent_box_corners(pos, radius, height))
    if np.any(depth <= 0):
        return 0.0, (0, 0, 0, 0)
    u0, v0 = np.clip(uv.min(0), 0, IMAGE)
    u1, v1 = np.clip(uv.max(0), 0, IMAGE)
    area = max(u1 - u0, 0) * max(v1 - v0, 0)
    return float(area / IMAGE**2), (float(u0), float(v0), float(u1), float(v1))


def solve_spawn_z(world, poses, target_frac: float, radius: float, height: float) -> float:
    """Distance z at which an agent on the map centre line fills `target_frac`
    of a CCTV image (mean over the cameras), found by bisection.

    The bbox fraction falls monotonically with z, so bisection converges.
    """
    x_mid = world.width / 2

    def mean_frac(z):
        return np.mean([bbox_fraction(p, np.array([x_mid, 0.0, z]), radius, height)[0] for p in poses])

    lo, hi = world.camera_z + 1.0, world.length - 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mean_frac(mid) > target_frac else (lo, mid)
    return 0.5 * (lo + hi)


# ================================================================ spawn / sim
def spawn_agents(world, rng, z0: float, areas=((5.0, 1.0), (7.0, 2.0), (10.0, 3.0))):
    """Put every agent near (width/2, z0), facing roughly +z, with no overlaps.

    `areas` is a list of (x half-width, z half-depth) around the spawn point.
    Each agent tries the smallest area first; when a big mesh (a tree) covers
    most of it, the next, larger area is tried.
    """
    placed = []
    for agent in world.agents:
        pos = None
        for x_half, z_jitter in areas:
            for _ in range(500):
                cand = np.array([rng.uniform(world.width / 2 - x_half, world.width / 2 + x_half), 0.0,
                                 rng.uniform(z0 - z_jitter, z0 + z_jitter)])
                clear_static = all(np.hypot(*(e.pos - cand)[[0, 2]]) > e.radius + agent.radius + 0.5
                                   for e in world.scenery)
                clear_agents = all(np.hypot(*(p - cand)[[0, 2]]) > 2 * agent.radius + 1.0 for p in placed)
                if clear_static and clear_agents:
                    pos = cand
                    break
            if pos is not None:
                break
        if pos is None:
            raise RuntimeError("no free spawn position")
        agent.pos = pos
        agent.dir = float(-math.pi / 2 + rng.normal(0, 0.15))
        placed.append(pos)


def simulate(world, walker, steps: int):
    """Run the walker; state[t] is the pose before step t (steps + 1 states)."""
    pos = [np.array([a.pos for a in world.agents])]
    dirs = [np.array([a.dir for a in world.agents])]
    speed, accel, omega, blocked = [], [], [], []
    for _ in range(steps):
        out = walker.step()
        pos.append(np.array([a.pos for a in world.agents]))
        dirs.append(np.array([a.dir for a in world.agents]))
        speed.append(out["speed"]); accel.append(out["accel"])
        omega.append(out["omega"]); blocked.append(out["blocked"])
    return dict(pos=np.stack(pos), dir=np.stack(dirs), speed=np.stack(speed),
                accel=np.stack(accel), omega=np.stack(omega), blocked=np.stack(blocked))


def set_state(world, states, t):
    for i, agent in enumerate(world.agents):
        agent.pos = states["pos"][t, i].copy()
        agent.dir = float(states["dir"][t, i])


# ==================================================================== render
def agent_mask(world, pose, background, agent):
    """Visible pixels of one agent: render it alone and compare to the
    agent-free background. Occlusion by scenery is included."""
    # place_agent() also puts agents in world.entities, so the other agents
    # must leave both lists, or _render_world draws them as plain entities.
    all_agents, all_entities = world.agents, world.entities
    world.agents = [agent]
    world.entities = [e for e in all_entities if e is agent or e not in all_agents]
    try:
        rgb = world.render_cctv(pose)
    finally:
        world.agents, world.entities = all_agents, all_entities
    return np.any(rgb != background, axis=-1)


def crop_around(rgb, box, out=128, min_side=32):
    """Square crop around a pixel box, resized to `out` (nearest)."""
    u0, v0, u1, v1 = box
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    side = max(min_side, 2.0 * max(u1 - u0, v1 - v0))
    l = int(np.clip(cu - side / 2, 0, IMAGE - side)); t = int(np.clip(cv - side / 2, 0, IMAGE - side))
    crop = Image.fromarray(rgb).crop((l, t, l + int(side), t + int(side)))
    return crop.resize((out, out), Image.Resampling.NEAREST)


def render(world, poses, states, output: Path):
    """Write the videos and frames; return per-frame bbox and mask stats."""
    n_agents, n_cams = len(world.agents), len(poses)
    steps = states["pos"].shape[0] - 1
    radius, height = world.agents[0].radius, world.agents[0].height
    bbox_frac = np.zeros((steps, n_cams, n_agents))
    bbox_px = np.zeros((steps, n_cams, n_agents, 4))
    mask_frac = np.zeros((steps, n_cams, n_agents))
    # The scene without agents never changes, so one background per camera.
    backgrounds = [world.render_cctv(p, render_agent=False) for p in poses]
    snaps = {}
    (output / "frames").mkdir(exist_ok=True)
    names = [f"multi_cctv_{k}.mp4" for k in range(n_cams)] + \
            [f"multi_agent_{i}_rgb.mp4" for i in range(n_agents)]
    with ExitStack() as stack:
        writers = [stack.enter_context(imageio.get_writer(
            str(output / name), format="FFMPEG", fps=FPS, codec="libx264", pixelformat="yuv420p",
            bitrate="8M", macro_block_size=1, ffmpeg_params=["-threads", "1"])) for name in names]
        for t in range(steps):
            set_state(world, states, t)
            for k, pose in enumerate(poses):
                rgb = world.render_cctv(pose)
                writers[k].append_data(rgb)
                for i, agent in enumerate(world.agents):
                    bbox_frac[t, k, i], bbox_px[t, k, i] = bbox_fraction(pose, agent.pos, radius, height)
                    mask_frac[t, k, i] = agent_mask(world, pose, backgrounds[k], agent).mean()
                if t in SNAP_TIMES:
                    snaps[(t, k)] = rgb
                    Image.fromarray(rgb).save(output / "frames" / f"cctv_{k}_t{t:03d}.png")
            for i, agent in enumerate(world.agents):
                writers[n_cams + i].append_data(world.render_obs(world.obs_fb, agent=agent))
            if (t + 1) % 30 == 0:
                print(f"RENDER frame {t + 1}/{steps}", flush=True)
    contact_sheet(world, snaps, bbox_px, bbox_frac, output / "contact_sheet.png")
    return bbox_frac, bbox_px, mask_frac


def contact_sheet(world, snaps, bbox_px, bbox_frac, path):
    """Rows = CCTVs. Each cell: the 512 frame at 256 px, and 4 agent crops."""
    n_cams, n_agents = bbox_px.shape[1], bbox_px.shape[2]
    cell_w, cell_h, head = 256 + 128, 256, 18
    sheet = Image.new("RGB", (len(SNAP_TIMES) * cell_w, n_cams * (cell_h + head)), (24, 27, 32))
    draw = ImageDraw.Draw(sheet)
    colors = [(255, 60, 60), (60, 140, 255), (60, 220, 90), (255, 200, 0)]
    for col, t in enumerate(SNAP_TIMES):
        for k in range(n_cams):
            x0, y0 = col * cell_w, k * (cell_h + head)
            rgb = snaps[(t, k)]
            full = Image.fromarray(rgb).resize((256, 256), Image.Resampling.BILINEAR)
            d = ImageDraw.Draw(full)
            for i in range(n_agents):
                if bbox_frac[t, k, i] > 0:
                    u0, v0, u1, v1 = (np.array(bbox_px[t, k, i]) / 2).tolist()
                    d.rectangle((u0 - 1, v0 - 1, u1 + 1, v1 + 1), outline=colors[i])
            sheet.paste(full, (x0, y0 + head))
            for i in range(n_agents):
                crop = crop_around(rgb, bbox_px[t, k, i], out=64)
                sheet.paste(crop, (x0 + 256 + 64 * (i % 2), y0 + head + 64 * (i // 2)))
            mean = 100 * bbox_frac[t, k].mean()
            draw.text((x0 + 4, y0 + 3), f"cctv {k}  t={t}  bbox {mean:.2f}%", fill="white")
    sheet.save(path)


def top_map(world, poses, states, path):
    """Top view with trajectories (one colour per agent) and CCTV markers."""
    top, scale = world.render_top_view(world.vis_fb, render_agent=True, return_scale=True)
    img = Image.fromarray(top)
    d = ImageDraw.Draw(img)

    def to_px(x, z):
        return (x * scale["x_scale"] + scale["x_offset"], z * scale["z_scale"] + scale["z_offset"])

    colors = [(255, 60, 60), (60, 140, 255), (60, 220, 90), (255, 200, 0)]
    for i in range(states["pos"].shape[1]):
        pts = [to_px(p[0], p[2]) for p in states["pos"][:, i]]
        d.line(pts, fill=colors[i], width=2)
        d.ellipse([pts[0][0] - 3, pts[0][1] - 3, pts[0][0] + 3, pts[0][1] + 3], outline=colors[i])
    for k, p in enumerate(poses):
        e, tg = to_px(p.eye[0], p.eye[2]), to_px(p.target[0], p.target[2])
        d.rectangle([e[0] - 4, e[1] - 4, e[0] + 4, e[1] + 4], fill=(255, 255, 255))
        d.line([e, tg], fill=(255, 255, 255), width=1)
        d.text((e[0] - 3, e[1] + 6), str(k), fill=(255, 255, 255))
    img.save(path)
    return {k: float(v) for k, v in scale.items()}


# ====================================================================== main
def generate(args):
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Scene. A high light over the map centre acts like the sun, so the far
    #    floor is lit like the near floor.
    params = DEFAULT_PARAMS.no_random()
    params.set("cam_fov_y", 60.0, 60.0, 60.0)
    settings = dict(width=args.width, length=args.length, num_scenery=args.num_scenery,
                    num_agents=4, agent_mesh="agent_robot", obs_width=AGENT_IMAGE, obs_height=AGENT_IMAGE,
                    window_width=IMAGE, window_height=IMAGE, render_mode="rgb_array",
                    camera_height=args.camera_height, camera_focus=(0.5, 0.8, 20.0),
                    camera_layout=args.camera_layout,
                    surround_z_range=(args.surround_z_min, args.surround_z_max),
                    scenery_clear_z=args.scenery_clear_z,
                    max_episode_steps=args.steps + 1)
    params.set("light_pos", [args.width / 2, 40.0, args.length / 2],
               [args.width / 2, 40.0, args.length / 2], [args.width / 2, 40.0, args.length / 2])
    env = gym.make("MiniWorld-FarCctvWalk-v0", params=params, **settings)
    world = env.unwrapped
    env.reset(seed=args.seed)
    radius, height = world.agents[0].radius, world.agents[0].height

    # 2. Spawn distance and camera focus.
    if args.camera_layout == "random":
        # new CCTV poses every episode (sampled in reset from the env seed); spawn near the walk start
        z0 = world.spawn_z
        world.camera_focus[2] = z0 + world.random_walk_ahead
        poses = world.cctv_poses()
    elif args.camera_layout == "surround":
        z0 = args.spawn_z if args.spawn_z is not None else 22.0
        focus_z = args.surround_focus_z if args.surround_focus_z is not None else 0.5 * (
            args.surround_z_min + args.surround_z_max
        )
        world.camera_focus[2] = focus_z
        poses = world.cctv_poses()
    else:
        poses = world.cctv_poses()
        z0 = solve_spawn_z(world, poses, args.target_frac, radius, height)
        for _ in range(5):
            world.camera_focus[2] = min(z0 + args.focus_offset, world.length - 1.0)
            poses = world.cctv_poses()
            z0 = solve_spawn_z(world, poses, args.target_frac, radius, height)
    spawn_agents(world, rng, z0)
    print(f"SCENE seed={args.seed} layout={args.camera_layout} spawn_z={z0:.2f} focus_z={world.camera_focus[2]:.2f}", flush=True)

    # 3. Walk, then render.
    walker = StochasticForwardWalker(world, WalkerConfig(), rng)
    states = simulate(world, walker, args.steps)
    bbox_frac, bbox_px, mask_frac = render(world, poses, states, args.output)
    scale = top_map(world, poses, states, args.output / "multi_map_2d.png")

    # 4. Save states and the size report.
    torch.save(dict({k: torch.from_numpy(np.asarray(v)) for k, v in states.items()},
                    cctv_eye=torch.tensor(np.stack([p.eye for p in poses])),
                    cctv_target=torch.tensor(np.stack([p.target for p in poses])),
                    cctv_fov_y=torch.tensor([p.fov_y for p in poses]),
                    bbox_frac=torch.from_numpy(bbox_frac), bbox_px=torch.from_numpy(bbox_px),
                    mask_frac=torch.from_numpy(mask_frac), top_view_scale=scale,
                    walker=WalkerConfig().__dict__, settings=settings),
               args.output / "states.pt")

    def stats(x, t):
        return dict(mean=float(100 * x[t].mean()), min=float(100 * x[t].min()), max=float(100 * x[t].max()))

    dist = np.linalg.norm((states["pos"][-1] - states["pos"][0])[:, [0, 2]], axis=1)
    report = dict(
        seed=args.seed, frames=args.steps, fps=FPS, map=[args.width, args.length], spawn_z=z0,
        camera_focus_z=float(world.camera_focus[2]), camera_height=args.camera_height,
        target_bbox_percent=100 * args.target_frac,
        bbox_percent={f"t{t}": stats(bbox_frac, t) for t in SNAP_TIMES},
        mask_percent={f"t{t}": stats(mask_frac, t) for t in SNAP_TIMES},
        speed_m_per_s=dict(start=(FPS * states["speed"][0]).tolist(), end=(FPS * states["speed"][-1]).tolist()),
        walk_distance_m=dist.tolist(),
        final_z=states["pos"][-1, :, 2].tolist(),
        heading_deg_from_plus_z=dict(
            std=float(np.degrees(np.std(states["dir"] + math.pi / 2))),
            max_abs=float(np.degrees(np.abs((states["dir"] + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi).max()))),
        blocked_steps=int(states["blocked"].sum()),
        elapsed_seconds=time.monotonic() - started,
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--width", type=float, default=40.0)
    parser.add_argument("--length", type=float, default=80.0)
    parser.add_argument("--num-scenery", type=int, default=36)
    parser.add_argument("--camera-height", type=float, default=10.0)
    parser.add_argument("--camera-layout", choices=("one_sided", "surround", "random"), default="one_sided")
    parser.add_argument("--scenery-clear-z", type=float, default=8.0)
    parser.add_argument("--spawn-z", type=float, default=None,
                        help="override spawn z (used by surround layout; default 22.0)")
    parser.add_argument("--surround-z-min", type=float, default=8.0)
    parser.add_argument("--surround-z-max", type=float, default=72.0)
    parser.add_argument("--surround-focus-z", type=float, default=None)
    parser.add_argument("--focus-offset", type=float, default=9.6,
                        help="CCTVs look at z = spawn_z + focus_offset")
    parser.add_argument("--target-frac", type=float, default=0.0015,
                        help="agent bbox area / CCTV image area at the spawn distance")
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
