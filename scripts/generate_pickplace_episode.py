#!/usr/bin/env python3
"""Generate one audited 120-frame episode. Exit 2 means trajectory rejection only."""

import argparse
from contextlib import ExitStack
import json
import os
import time
from pathlib import Path

# This import must precede MiniWorld imports so headless GL is configured first.
from scripts.generate_videos import BlockMoverPolicy, CORNER_CAMERA_NAMES, _render_corner_cameras
import gymnasium as gym
import imageio.v2 as imageio

import numpy as np
from PIL import Image, ImageDraw
import torch

from miniworld.entity import Box
from miniworld.objmesh import ObjMesh
from miniworld.params import DEFAULT_PARAMS


FPS = 15
CAMERA = dict(camera_height=8.0, camera_inset=1.0, camera_fov_y=60.0)
EPS = 1e-6


class Rejected(RuntimeError):
    """A simulated trajectory does not meet the dataset contract."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def describe(ent, index):
    mesh = getattr(ent, "mesh", None)
    mesh_path = next((Path(p) for p, m in ObjMesh.cache.items() if m is mesh), None)
    mesh_name = mesh_path.stem if mesh_path else None
    color = getattr(ent, "color", None)
    if color is None and mesh_name and mesh_name.startswith("ball_"):
        color = mesh_name.removeprefix("ball_")
    result = dict(id=index, type=type(ent).__name__, pos=ent.pos.tolist(), dir=float(ent.dir),
                  radius=float(ent.radius), height=float(ent.height), color=color,
                  is_static=bool(ent.is_static), mesh_name=mesh_name,
                  mesh_asset=f"meshes/{mesh_path.name}" if mesh_path else None,
                  texture=getattr(ent, "tex_name", None))
    for key in ("size", "scale", "color_vec", "cam_height", "cam_fwd_disp", "cam_pitch", "cam_fov_y"):
        if hasattr(ent, key):
            result[key] = np.asarray(getattr(ent, key)).tolist()
    if result["texture"]:
        result["texture_asset"] = f"textures/{result['texture']}_1.png"
    return result


def snapshot(world, objects, ids):
    return dict(object_pos=np.array([e.pos for e in objects], dtype=np.float64),
                object_dir=np.array([e.dir for e in objects], dtype=np.float64),
                agent_pos=np.array([a.pos for a in world.agents], dtype=np.float64),
                agent_dir=np.array([a.dir for a in world.agents], dtype=np.float64),
                carrying_ids=np.array([ids[a.carrying] if a.carrying is not None else -1
                                       for a in world.agents], dtype=np.int64))


def restore(world, objects, state):
    # Snapshot assignment is only for rendering; the policy never teleports.
    for i, ent in enumerate(objects):
        ent.pos, ent.dir = state["object_pos"][i].copy(), float(state["object_dir"][i])
    for i, agent in enumerate(world.agents):
        agent.pos, agent.dir = state["agent_pos"][i].copy(), float(state["agent_dir"][i])
        held = int(state["carrying_ids"][i])
        agent.carrying = objects[held] if held >= 0 else None
    world.agent = world.agents[0]


def audit(world, objects, previous, current, frame):
    require(all(np.isfinite(v).all() for v in current.values()), f"nonfinite state at frame {frame}")
    held = current["carrying_ids"]
    require(len(set(held[held >= 0])) == int((held >= 0).sum()), f"duplicate ownership at frame {frame}")
    max_error = 0.0
    for i, ent in enumerate(objects):
        xz = current["object_pos"][i, [0, 2]]
        require(np.all(xz - ent.radius >= -EPS) and np.all(xz + ent.radius <= 16 + EPS),
                f"object {i} cylinder outside room at frame {frame}")
    for i, agent in enumerate(world.agents):
        xz = current["agent_pos"][i, [0, 2]]
        require(np.all(xz - agent.radius >= -EPS) and np.all(xz + agent.radius <= 16 + EPS),
                f"agent {i} cylinder outside room at frame {frame}")
        if held[i] >= 0:
            obj = int(held[i])
            require(isinstance(objects[obj], Box), f"agent {i} holds a non-box at frame {frame}")
            heading = current["agent_dir"][i]
            expected = current["agent_pos"][i] + np.array([np.cos(heading), 0, -np.sin(heading)]) * (
                1.05 * (agent.radius + objects[obj].radius + world.max_forward_step))
            expected[1] += max(agent.cam_height - objects[obj].height - 0.3, 0)
            error = float(np.linalg.norm(expected - current["object_pos"][obj]))
            max_error = max(max_error, error)
            angle_error = (current["object_dir"][obj] - heading + np.pi) % (2 * np.pi) - np.pi
            require(error <= EPS and abs(angle_error) <= EPS, f"incorrect carry pose at frame {frame}")
    if previous is not None:
        old_held = previous["carrying_ids"]
        for obj in set(old_held[old_held >= 0]) & set(held[held >= 0]):
            require(np.array_equal(np.flatnonzero(old_held == obj), np.flatnonzero(held == obj)),
                    f"object {obj} changed owner without a visible drop at frame {frame}")
        for obj in range(len(objects)):
            if obj not in old_held and obj not in held:
                require(np.array_equal(previous["object_pos"][obj], current["object_pos"][obj])
                        and previous["object_dir"][obj] == current["object_dir"][obj],
                        f"unheld object {obj} moved at frame {frame}")
    return max_error


def simulate(env, objects, steps):
    world = env.unwrapped
    ids = {ent: i for i, ent in enumerate(objects)}
    policies = []
    for agent in world.agents:
        world.agent = agent
        policies.append(BlockMoverPolicy(env))
    world.agent = world.agents[0]
    states, actions, events, cycles = [snapshot(world, objects, ids)], [], [], []
    pending = {}
    carry_error = audit(world, objects, None, states[0], 0)
    for t in range(steps):
        chosen = []
        for agent, policy in zip(world.agents, policies):
            world.agent = agent
            chosen.append(int(policy.action(t)))
        world.agent = world.agents[0]
        probed = snapshot(world, objects, ids)
        require(all(np.array_equal(probed[k], states[-1][k]) for k in probed),
                f"policy changed actual state before action {t}")
        _, _, terminated, truncated, _ = env.step(np.array(chosen, dtype=np.int64))
        current, previous = snapshot(world, objects, ids), states[-1]
        carry_error = max(carry_error, audit(world, objects, previous, current, t + 1))
        for i, (before, after) in enumerate(zip(previous["carrying_ids"], current["carrying_ids"])):
            if before == after:
                continue
            require(before == -1 or after == -1, f"agent {i} changed carried box at frame {t + 1}")
            if after >= 0:
                require(chosen[i] == world.actions.pickup, f"pickup without pickup action at {t}")
                pending[i] = dict(agent_id=i, object_id=int(after), pickup_frame=t + 1,
                                  pickup_action_frame=t, source_frame=t,
                                  source_pos=previous["object_pos"][after].tolist(),
                                  pickup_pos=current["object_pos"][after].tolist(),
                                  pickup_agent_pos=current["agent_pos"][i].tolist())
                events.append(dict(event="pickup", **pending[i]))
            else:
                require(chosen[i] == world.actions.drop and i in pending,
                        f"drop without recorded pickup/action at {t}")
                transfer = pending.pop(i)
                drop = current["object_pos"][before]
                agent_drop = current["agent_pos"][i]
                displacement = float(np.linalg.norm((drop - transfer["source_pos"])[[0, 2]]))
                agent_displacement = float(np.linalg.norm((agent_drop - transfer["pickup_agent_pos"])[[0, 2]]))
                transfer.update(drop_frame=t + 1, drop_action_frame=t, drop_pos=drop.tolist(),
                                drop_agent_pos=agent_drop.tolist(), displacement=displacement,
                                agent_displacement=agent_displacement,
                                qualifies=bool(t + 1 < steps and displacement >= 2.0
                                               and agent_displacement >= 2.0 and abs(drop[1]) <= EPS))
                cycles.append(transfer)
                events.append(dict(event="drop", **transfer))
        actions.append(chosen)
        states.append(current)
        if (t + 1) % 30 == 0:
            print(f"SIMULATE frame={t + 1}/{steps} completed_cycles={len(cycles)}", flush=True)
        require(not (terminated or truncated) or t == steps - 1, f"early episode end at frame {t + 1}")
    validation = dict(passed=True, num_states=steps + 1, finite_states=True,
                      agent_cylinders_in_bounds=True, object_cylinders_in_bounds=True, unique_ownership=True,
                      unheld_objects_unchanged=True, carried_poses_valid=True,
                      max_carry_position_error=carry_error, collision_free_checked=False,
                      policy_state_unchanged=True)
    return states, actions, events, cycles, list(pending.values()), validation


def render(env, objects, states, transfer, output):
    world = env.unwrapped
    restore(world, objects, states[0])
    top, scale = world.render_top_view(world.vis_fb, render_agent=True, return_scale=True)
    if top.shape != (512, 512, 3):
        raise RuntimeError(f"incorrect map shape: {top.shape}")
    Image.fromarray(top).save(output / "multi_map_2d.png")
    names = [f"multi_agent_{i}_rgb.mp4" for i in range(4)]
    names += [f"multi_corner_{name}.mp4" for name in CORNER_CAMERA_NAMES]
    p, d = transfer["pickup_frame"], transfer["drop_frame"]
    selected = [("before", p - 1), ("pickup", p), ("carry", (p + d) // 2), ("drop", d)]
    sheet = Image.new("RGB", (4 * 512, 2 * 544), (24, 27, 32))
    draw = ImageDraw.Draw(sheet)
    frame_checks = []
    with ExitStack() as stack:
        writers = [stack.enter_context(imageio.get_writer(
            str(output / name), format="FFMPEG", fps=FPS, codec="libx264", pixelformat="yuv420p",
            bitrate="8M", ffmpeg_params=["-threads", "1"])) for name in names]
        for t, state in enumerate(states[:-1]):
            restore(world, objects, state)
            for i, agent in enumerate(world.agents):
                rgb = world.render_obs(world.obs_fb, agent=agent)
                if rgb.shape != (64, 64, 3):
                    raise RuntimeError(f"incorrect agent frame shape: {rgb.shape}")
                writers[i].append_data(rgb)
                for col, (label, frame) in enumerate(selected):
                    if t == frame:
                        file = f"transfer_1_{label}_agent_{i}.png"
                        Image.fromarray(rgb).save(output / file)
                        frame_checks.append(dict(frame=t, stream=names[i], reference=file))
                        if i == transfer["agent_id"]:
                            sheet.paste(Image.fromarray(rgb).resize((512, 512), Image.Resampling.NEAREST),
                                        (col * 512, 32))
                            draw.text((col * 512 + 8, 8), f"{label} frame {t} | agent {i} | 64px nearest", fill="white")
            # The existing helper holds four CCTV images for this frame only.
            corners = _render_corner_cameras(env, **CAMERA)
            for i, rgb in enumerate(corners):
                if rgb.shape != (512, 512, 3):
                    raise RuntimeError(f"incorrect CCTV frame shape: {rgb.shape}")
                writers[4 + i].append_data(rgb)
                for col, (label, frame) in enumerate(selected):
                    if t == frame:
                        file = f"transfer_1_{label}_corner_{CORNER_CAMERA_NAMES[i]}.png"
                        Image.fromarray(rgb).save(output / file)
                        frame_checks.append(dict(frame=t, stream=names[4 + i], reference=file))
                        if i == 0:
                            sheet.paste(Image.fromarray(rgb), (col * 512, 576))
                            draw.text((col * 512 + 8, 552), f"{label} frame {t} | CCTV {CORNER_CAMERA_NAMES[0]}", fill="white")
    sheet.save(output / "transfer_1_contact_sheet.png")
    checks = {}
    for i, name in enumerate(names):
        references = {r["frame"]: r for r in frame_checks if r["stream"] == name}
        errors = []
        size = 64 if i < 4 else 512
        with imageio.get_reader(str(output / name), format="FFMPEG",
                               input_params=["-threads", "1"], output_params=["-threads", "1"]) as reader:
            metadata = reader.get_meta_data()
            count = 0
            correct_shapes = True
            for frame, decoded in enumerate(reader):
                count += 1
                correct_shapes &= decoded.shape == (size, size, 3)
                if frame in references:
                    reference = np.asarray(Image.open(output / references[frame]["reference"]))
                    error = float(np.abs(decoded.astype(np.float32) - reference.astype(np.float32)).mean())
                    errors.append(error)
                    references[frame]["mean_absolute_pixel_error"] = error
        seconds = count / metadata["fps"]
        # Chroma subsampling changes a larger fraction of a 64px image's sharp
        # colored edges than it does at 512px. Keep explicit per-size tolerances.
        pixel_tolerance = 6.0 if size == 64 else 3.0
        passed = (count == len(states) - 1 and correct_shapes and abs(metadata["fps"] - FPS) < 1e-6
                  and len(errors) == len(references) == 4 and all(error < pixel_tolerance for error in errors))
        checks[name] = dict(passed=bool(passed), num_frames=count, seconds=seconds,
                            width=size, height=size, fps=metadata["fps"], method="full_ffmpeg_decode",
                            reference_frames_compared=len(errors), max_reference_pixel_error=max(errors, default=0.0),
                            reference_pixel_tolerance=pixel_tolerance)
        if not passed:
            raise RuntimeError(f"video validation failed: {name}: {checks[name]}")
    return {k: float(v) for k, v in scale.items()}, checks, frame_checks


def generate(args):
    started = time.monotonic()
    print(f"START seed={args.seed}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("output directory must be empty")
    params = DEFAULT_PARAMS.no_random()
    for name, value in dict(forward_step=0.5, forward_drift=0.0, turn_step=90.0, cam_fov_y=60.0).items():
        params.set(name, value, value, value)
    settings = dict(size=16, num_agents=4, agent_mesh="agent_robot",
                    num_blocks=int(np.random.default_rng(args.seed).integers(6, 11)),
                    ensure_base_palette=True, box_and_ball=True, num_static_objects=12,
                    static_object_meshes=["office_desk", "office_chair", "barrel", "cone", "tree_pine"],
                    static_object_spacing=3.0, blocks_static=True, block_size_xy=0.7, block_height=0.7,
                    grid_mode=False, agent_box_allow_overlap=False, box_allow_overlap=False,
                    floor_tex_randomize=True, wall_tex_randomize=True, box_tex_randomize=True,
                    domain_rand=False, obs_width=64, obs_height=64, window_width=512, window_height=512,
                    render_mode="rgb_array", view="agent")
    env_id = "MiniWorld-MovingBlockWorld-v0"
    env = gym.make(env_id, params=params, **settings)
    try:
        world = env.unwrapped
        world.max_episode_steps = args.steps + 1
        env.reset(seed=args.seed)
        for agent in world.agents:
            agent.dir = 0.0
        objects = [e for e in world.entities if e not in world.agents]
        object_meta = [describe(e, i) for i, e in enumerate(objects)]
        agent_meta = [dict(describe(a, i), carrying_id=-1) for i, a in enumerate(world.agents)]
        require(all(np.isfinite([e.radius, e.height]).all() for e in objects + list(world.agents)),
                "nonfinite entity dimensions")
        rooms = [dict(outline=r.outline.tolist(), wall_height=float(r.wall_height), no_ceiling=r.no_ceiling,
                      **{f"{k}_tex": getattr(r, f"{k}_tex_name") for k in ("floor", "wall", "ceil")})
                 for r in world.rooms]
        scene = dict(schema_version=1, env_id=env_id, seed=args.seed, env_settings=settings,
                     max_episode_steps=world.max_episode_steps, initial_heading=0.0,
                     params={k: np.asarray(v.default).tolist() for k, v in params.params.items()},
                     objects=object_meta, agents=agent_meta, rooms=rooms, corner_cameras=CAMERA,
                     asset_root="miniworld", texture_variant=1, policy="BlockMoverPolicy",
                     object_id_order="world.entities excluding agents", fps=FPS, num_frames=args.steps,
                     frame_convention="state[t] precedes action[t]; pickup/drop_frame is the resulting state index")
        print(f"SCENE ready seed={args.seed} blocks={settings['num_blocks']}", flush=True)
        states, actions, events, cycles, pending, validation = simulate(env, objects, args.steps)
        transfers = [t for t in cycles if t["qualifies"]]
        if len(transfers) < args.min_transfers:
            raise Rejected(f"only {len(transfers)} qualifying transfers; need {args.min_transfers}")
        write_json(args.output / "scene.json", scene)
        arrays = {key: np.stack([s[key] for s in states]) for key in states[0]}
        full = {key: torch.from_numpy(value) for key, value in arrays.items()}
        full.update(object_ids=list(range(len(objects))), object_radius=torch.tensor([e.radius for e in objects]),
                    object_height=torch.tensor([e.height for e in objects]),
                    object_color=[e["color"] for e in object_meta], object_type=[e["type"] for e in object_meta],
                    objects=object_meta, agents=agent_meta, events=events)
        torch.save(full, args.output / "multi_object_states.pt")
        print(f"RENDER seed={args.seed} qualifying_transfers={len(transfers)}", flush=True)
        scale, video_checks, references = render(env, objects, states, transfers[0], args.output)
        pos = arrays["agent_pos"].astype(np.float32)
        heading = np.mod(arrays["agent_dir"], 2 * np.pi).astype(np.float32)
        multi = dict(pos=pos[:-1], dir=heading[:-1], delta_xz=np.diff(pos, axis=0)[:, :, [0, 2]],
                     delta_dir=(np.diff(heading, axis=0) + np.pi) % (2 * np.pi) - np.pi)
        legacy = {f"agent_{k}" if k in ("pos", "dir") else k: torch.from_numpy(v[:, 0])
                  for k, v in multi.items()}
        legacy.update({f"multi_agent_{k}": torch.from_numpy(v) for k, v in multi.items()})
        legacy.update(actions=torch.tensor(actions, dtype=torch.int64),
                      carrying_ids=full["carrying_ids"][:-1], top_view_scale=scale)
        torch.save(legacy, args.output / "multi_actions.pt")
        report = dict(status="complete", seed=args.seed, num_frames=args.steps, fps=FPS,
                      num_agents=4, num_blocks=settings["num_blocks"], min_transfers=args.min_transfers,
                      num_completed_transfers=len(transfers), transfers=transfers, all_cycles=cycles,
                      active_pending=pending, validation=validation, video_checks=video_checks,
                      video_dimensions=dict(agent=[64, 64], cctv=[512, 512]),
                      frame_references=references, contact_sheet="transfer_1_contact_sheet.png",
                      compressed_frame_comparison="passed: four reference frames per stream; mean pixel error < 6/255 for agent64 and < 3/255 for CCTV512",
                      elapsed_seconds=time.monotonic() - started)
        write_json(args.output / "report.json", report)  # Completion marker: always written last.
        print(f"COMPLETE seed={args.seed} frames={args.steps} transfers={len(transfers)}", flush=True)
    except Rejected as exc:
        write_json(args.output / "rejection.json", dict(status="rejected", seed=args.seed, reason=str(exc)))
        raise
    finally:
        env.close()


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage()
        self.exit(1, f"{self.prog}: error: {message}\n")


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=120, choices=[120], help="fixed dataset frame contract")
    parser.add_argument("--min-transfers", type=int, default=2)
    args = parser.parse_args()
    if args.seed < 0 or args.min_transfers < 2:
        parser.error("seed must be nonnegative and min-transfers must be at least 2")
    try:
        generate(args)
    except Rejected as exc:
        print(f"REJECTED seed={args.seed}: {exc}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
