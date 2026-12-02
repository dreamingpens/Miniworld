#!/usr/bin/env python3
"""Generate small, audited pickup/carry/drop videos without changing existing datasets.

Run from the repository root with:
    MINIWORLD_HEADLESS=1 .venv/bin/python -m scripts.generate_blockmover_samples
"""

import argparse
import json
from pathlib import Path

# Import the existing generator first so its headless setup precedes MiniWorld.
from scripts.generate_videos import BlockMoverPolicy
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from miniworld.entity import Box
from miniworld.params import DEFAULT_PARAMS


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def capture(world, step, action, phase):
    views = [
        world.render(),
        world.render_top_view(world.vis_fb, render_agent=True),
        world.render_camera(
            np.array([1.0, 8.0, 1.0]),
            np.array([6.0, 0.75, 6.0]),
            frame_buffer=world.vis_fb,
            fov_y=65,
            render_agent=True,
        ),
    ]
    canvas = Image.new("RGB", (1536, 576), (24, 27, 32))
    draw = ImageDraw.Draw(canvas)
    for i, (view, title) in enumerate(zip(views, ["Agent view", "Top view", "Fixed camera"])):
        canvas.paste(Image.fromarray(view), (512 * i, 32))
        draw.text((512 * i + 12, 5), title, font=font(19), fill="white")
    held = world.agent.carrying
    status = "empty" if held is None else f"{held.color} box (base y={held.pos[1]:.2f})"
    draw.text((12, 549), f"Step {step} | {action} | {phase} | carrying: {status}", font=font(17), fill="white")
    return np.array(canvas)


def state(world, boxes, step, action, phase):
    held = world.agent.carrying
    return {
        "step": step,
        "action": action,
        "phase": phase,
        "agent_pos": world.agent.pos.tolist(),
        "agent_dir": float(world.agent.dir),
        "carrying": boxes.index(held) if held is not None else None,
        "box_pos": [box.pos.tolist() for box in boxes],
    }


def make_contact_sheet(frames, transfer, destination):
    pickup, drop = transfer["pickup_step"], transfer["drop_step"]
    mid = (pickup + drop) // 2
    selected = [pickup - 1, pickup, mid, drop]
    labels = ["Before pickup", "Picked up", "Carrying", "Dropped"]
    sheet = Image.new("RGB", (1024, 584), (24, 27, 32))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 6), f"{transfer['color']} box | displacement {transfer['displacement']:.2f} | agent + top views", font=font(20), fill="white")
    for col, (idx, label) in enumerate(zip(selected, labels)):
        frame = Image.fromarray(frames[idx])
        draw.text((col * 256 + 8, 36), f"{label} (step {idx})", font=font(15), fill="white")
        sheet.paste(frame.crop((0, 32, 512, 544)).resize((256, 256)), (col * 256, 64))
        sheet.paste(frame.crop((512, 32, 1024, 544)).resize((256, 256)), (col * 256, 320))
    sheet.save(destination)


def generate(args, seed):
    folder = args.output / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    params = DEFAULT_PARAMS.no_random()
    for name, value in [("forward_step", 0.5), ("forward_drift", 0.0), ("turn_step", 90.0)]:
        params.set(name, value, value, value)
    env = gym.make(
        "MiniWorld-MovingBlockWorld-v0",
        size=12, num_agents=1, num_blocks=4, blocks_static=True,
        block_size_xy=0.7, block_height=0.7, grid_mode=False,
        agent_box_allow_overlap=False, box_allow_overlap=False,
        agent_mesh="agent_robot", params=params, domain_rand=False,
        window_width=512, window_height=512, obs_width=64, obs_height=64,
        render_mode="rgb_array", floor_tex="concrete", wall_tex="white",
    )
    world = env.unwrapped
    world.max_episode_steps = args.max_steps + 1
    frames, records, transfers = [], [], []
    active = None
    try:
        env.reset(seed=seed)
        world.agent.dir = 0.0
        boxes = [ent for ent in world.entities if isinstance(ent, Box)]
        policy = BlockMoverPolicy(env)
        frames.append(capture(world, 0, "reset", policy.phase))
        records.append(state(world, boxes, 0, None, policy.phase))
        with imageio.get_writer(str(folder / "sample.mp4"), fps=args.fps, codec="libx264", pixelformat="yuv420p", ffmpeg_params=["-crf", "20"]) as writer:
            writer.append_data(frames[-1])
            for step in range(1, args.max_steps + 1):
                before = world.agent.carrying
                old_positions = [box.pos.copy() for box in boxes]
                action = policy.action(step - 1)
                _, _, terminated, truncated, _ = env.step(action)
                after = world.agent.carrying
                action_name = world.actions(action).name
                records.append(state(world, boxes, step, int(action), policy.phase))
                frames.append(capture(world, step, action_name, policy.phase))
                writer.append_data(frames[-1])
                if before is None and after is not None:
                    box_id = boxes.index(after)
                    active = {
                        "box_id": box_id, "color": after.color, "pickup_step": step,
                        "source_pos": old_positions[box_id].tolist(),
                        "pickup_pos": after.pos.tolist(),
                        "pickup_agent_pos": world.agent.pos.tolist(),
                    }
                    print(f"seed={seed} step={step} PICKUP {after.color} y={after.pos[1]:.3f}", flush=True)
                elif before is not None and after is None:
                    if active is None:
                        raise RuntimeError("drop without a recorded pickup")
                    active["drop_step"] = step
                    active["drop_pos"] = before.pos.tolist()
                    active["displacement"] = float(np.linalg.norm((before.pos - np.array(active["source_pos"]))[[0, 2]]))
                    active["agent_displacement"] = float(np.linalg.norm((world.agent.pos - np.array(active["pickup_agent_pos"]))[[0, 2]]))
                    transfers.append(active)
                    print(f"seed={seed} step={step} DROP {before.color} displacement={active['displacement']:.3f}", flush=True)
                    active = None
                    if len(transfers) >= args.transfers:
                        break
                if step % 25 == 0:
                    print(f"seed={seed} step={step} phase={policy.phase}", flush=True)
                if terminated or truncated:
                    break
        if len(transfers) < args.transfers:
            raise RuntimeError(f"seed {seed}: only {len(transfers)} completed transfers")
        # Check the whole recorded trajectory, not just the final position.
        max_carry_error = 0.0
        unexpected_moves = []
        for prev, current in zip(records, records[1:]):
            for i, (p, q) in enumerate(zip(prev["box_pos"], current["box_pos"])):
                if i not in (prev["carrying"], current["carrying"]) and not np.allclose(p, q):
                    unexpected_moves.append([current["step"], i])
            held = current["carrying"]
            if held is not None:
                heading = current["agent_dir"]
                expected = np.array(current["agent_pos"]) + np.array([np.cos(heading), 0, -np.sin(heading)]) * 1.05 * (world.agent.radius + boxes[held].radius + world.max_forward_step)
                expected[1] += max(world.agent.cam_height - boxes[held].height - 0.3, 0)
                max_carry_error = max(max_carry_error, float(np.linalg.norm(expected - current["box_pos"][held])))
        valid = not unexpected_moves and max_carry_error < 1e-5 and all(
            t["displacement"] >= 2 and t["agent_displacement"] >= 2 and abs(t["drop_pos"][1]) < 1e-6
            for t in transfers
        )
        report = {
            "seed": seed, "fps": args.fps, "frame_count": len(frames),
            "config": {"num_agents": 1, "num_blocks": 4, "room_size": 12, "block_size": [0.7, 0.7, 0.7], "forward_step": 0.5, "turn_step": 90, "blocks_static": True, "agent_box_allow_overlap": world.agent_box_allow_overlap, "box_allow_overlap": world.box_allow_overlap, "grid_mode": False},
            "box_colors": [b.color for b in boxes], "transfers": transfers,
            "validation": {"passed": valid, "max_carry_position_error": max_carry_error, "unexpected_unheld_box_moves": unexpected_moves},
        }
        (folder / "report.json").write_text(json.dumps(report, indent=2))
        (folder / "trajectory.json").write_text(json.dumps(records, indent=2))
        for i, transfer in enumerate(transfers, 1):
            make_contact_sheet(frames, transfer, folder / f"transfer_{i}_frames.png")
            for name, idx in [("before", transfer["pickup_step"] - 1), ("pickup", transfer["pickup_step"]), ("carry", (transfer["pickup_step"] + transfer["drop_step"]) // 2), ("drop", transfer["drop_step"])]:
                Image.fromarray(frames[idx]).save(folder / f"transfer_{i}_{name}.png")
        # Short animated preview is a subset of the same video frames.
        first = transfers[0]
        preview = [Image.fromarray(f).resize((768, 288)) for f in frames[max(0, first["pickup_step"] - 3):first["drop_step"] + 1]]
        preview[0].save(folder / "preview.gif", save_all=True, append_images=preview[1:], duration=round(1000 / args.fps), loop=0)
        if not valid:
            raise RuntimeError(f"seed {seed}: trajectory audit failed")
        print(f"COMPLETE seed={seed} frames={len(frames)} transfers={len(transfers)}", flush=True)
        return report
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/blockmover_samples"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--transfers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Mesh/texture caches retain GL objects after an environment closes. A fresh
    # process per sample prevents reuse of resources from a destroyed context.
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(processes=1, maxtasksperchild=1) as pool:
        reports = pool.starmap(generate, [(args, seed) for seed in args.seeds], chunksize=1)
    (args.output / "summary.json").write_text(json.dumps(reports, indent=2))
    print("ALL SAMPLES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
