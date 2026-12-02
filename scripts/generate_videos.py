#!/usr/bin/env python3

"""
scripts.generate_videos

Generate MiniWorld rollout videos (RGB + depth) plus action/trajectory metadata for a simple
agent policy. Intended for quick single-rollout generation and debugging.

Basic usage:
  python -m scripts.generate_videos \
    --env-name MiniWorld-MovingBlockWorld-v0 \
    --steps 300 --out-prefix ./out/run1

Outputs (written using <out-prefix>):
  - <out-prefix>_rgb.mp4          RGB rollout video (T frames)
  - <out-prefix>_depth.pt         Raw depth tensor float32, shape (T,H,W,1)
  - <out-prefix>_actions.pt       Dict with:
        actions (T,), agent_pos (T,3), delta_xz (T,2), delta_dir (T,), agent_dir (T,)

Optional debug/map outputs:
  - --debug-join                  Saves <out-prefix>_debug.mp4 (RGB | top-view side-by-side)
  - --output-2d-map               Saves <out-prefix>_map_2d.mp4 and stores top_view_scale in actions.pt
  - --four-corner-cameras         Saves four fixed-camera MP4s and a 2x2 montage
  - --num-agents 3|4              Runs multiple agents and saves every first-person view

Key flag groups:
  Rendering:
    --render-width/--render-height     RGB video resolution (env.render())
    --obs-width/--obs-height           Depth/obs buffer resolution

  Episode / environment:
    --room-size, --spawn-wall-buffer, --no-time-limit, --domain-rand, --heading-zero,
    --agent-center-start

  Discrete motion / camera:
    --turn-step-deg, --forward-step, --cam-fov-y, --even-lighting

  Blocks / dynamics (MovingBlockWorld):
    --grid-mode + --grid-vel-min/max [--grid-cardinal-only], --blocks-static, --num-blocks,
    --num-blocks-min/max, --ensure-base-palette, --block-size-xy, --block-height,
    overlap/orientation flags (e.g., --box-allow-overlap, --agent-box-allow-overlap, --box-random-orientation)

  Textures:
    --floor-tex, --wall-tex, --ceil-tex, --box-tex, plus randomizers:
    --randomize-(wall|floor|box)-tex, --box-and-ball

Policies (--policy):
  biased_random (default): forward-biased random walk with wall avoidance knobs:
    --forward-prob, --turn-left-weight, --turn-right-weight, --wall-buffer,
    --avoid-turning-into-walls, --lookahead-mult
  biased_walk_v2: wall-biased exploration with periodic "look" toward center (uses --forward-prob, --observe-steps)
  back_and_forth: straight segments then turn around (uses --segment-len)
  center_rotate: random left/right/NOOP (NOOP encoded as action id 4)
  do_nothing: always NOOP (action id 4)
  edge_plus: cycles between edge centers and pauses to observe (uses --observe-steps)
  peeakboo / peekaboo_motion: inward/outward observation cycles (uses --observe-steps / --observe-inward-steps / --observe-outward-steps)
  blockmover: pick up and relocate blocks (forces collisions on)

Headless rendering (servers):
  Set MINIWORLD_HEADLESS=1 to force pyglet + software GL headless mode:
    MINIWORLD_HEADLESS=1 python -m scripts.generate_videos ...

Notes:
  Dataset/multi-generation flags (--dataset-root, --num-videos, etc.) are DEPRECATED in this
  script; use scripts.generate_videos_batch for large-scale generation.

Command to generate one sample from the textured training set used in the FloWM paper:
python -m scripts.generate_videos \
  --env-name MiniWorld-MovingBlockWorld-v0 \
  --turn-step-deg 90 --forward-step 1.0 --heading-zero \
  --grid-mode --grid-vel-min -1 --grid-vel-max 1 --no-time-limit \
  --render-width 256 --render-height 256 --obs-width 256 --obs-height 256 \
  --steps 500 --output-2d-map --room-size 16 \
  --block-size-xy 0.7 --block-height 1.5 \
  --agent-box-allow-overlap --box-allow-overlap --grid-cardinal-only \
  --policy biased_walk_v2 --forward-prob 0.90 --cam-fov-y 60 \
  --num-blocks-min 6 --num-blocks-max 10 --ensure-base-palette \
  --out-prefix ./out/tex --debug-join \
  --randomize-wall-tex --randomize-floor-tex --randomize-box-tex --box-and-ball \
  --num-static-objects 12 --static-object-spacing 3.0 \
  --four-corner-cameras --corner-camera-height 8

"""


import argparse
import math
import os
import sys
from typing import Tuple, Optional

import gymnasium as gym
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace
from pathlib import Path


def _is_truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _should_enable_headless() -> bool:
    # Explicit opt-in via env var takes precedence
    if _is_truthy(os.environ.get("MINIWORLD_HEADLESS", "")):
        return True
    # Respect existing pyglet hint if already set by caller
    if _is_truthy(os.environ.get("PYGLET_HEADLESS", "")):
        return True
    # Fall back to auto-detect on Linux and other Unix systems that use
    # X11/Wayland.  macOS normally has neither variable even in a graphical
    # session, and forcing pyglet's EGL backend there fails because macOS does
    # not provide libEGL.
    if (
        os.name != "nt"
        and sys.platform != "darwin"
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        return True
    return False

_HEADLESS_MODE = _should_enable_headless()

if _HEADLESS_MODE:
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
    os.environ.setdefault("MESA_GL_VERSION_OVERRIDE", "3.3")
    os.environ.setdefault("MESA_GLSL_VERSION_OVERRIDE", "330")

import multiprocessing as mp
if mp.get_start_method(allow_none=True) != "spawn":
    mp.set_start_method("spawn", force=True)

# optional: avoid hidden X/GLX “shadow window” (only when headless)
import pyglet
if _HEADLESS_MODE:
    pyglet.options['shadow_window'] = False

import miniworld
from miniworld.params import DEFAULT_PARAMS
from miniworld.entity import Box
from miniworld.miniworld import MiniWorldEnv


def build_env(args) -> gym.Env:
    view_mode = "top" if args.top_view else "agent"
    env_kwargs = {
        "view": view_mode,
        "render_mode": "rgb_array",
        "num_agents": int(getattr(args, "num_agents", 1)),
        # Observation buffer size (used by render_obs and default depth)
        "obs_width": int(args.obs_width),
        "obs_height": int(args.obs_height),
        # Human/render buffer size (controls env.render() RGB video resolution)
        "window_width": int(args.render_width),
        "window_height": int(args.render_height),
    }
    if getattr(args, "agent_mesh", None):
        env_kwargs["agent_mesh"] = str(args.agent_mesh)

    # Room size if provided
    if args.room_size is not None:
        env_kwargs["size"] = int(args.room_size)

    # Floor texture override if provided
    if getattr(args, "floor_tex", None):
        env_kwargs["floor_tex"] = str(args.floor_tex)
    # Wall/Ceiling texture override if provided
    if getattr(args, "wall_tex", None):
        env_kwargs["wall_tex"] = str(args.wall_tex)
    if getattr(args, "ceil_tex", None):
        env_kwargs["ceil_tex"] = str(args.ceil_tex)
    # Box texture override if provided
    if getattr(args, "box_tex", None):
        env_kwargs["box_tex"] = str(args.box_tex)
    # Per-box texture randomization (overrides box_tex if set)
    if getattr(args, "randomize_box_tex", False):
        env_kwargs["box_tex_randomize"] = True
    # Wall/Floor randomization flags (override respective specific tex if set)
    if getattr(args, "randomize_wall_tex", False):
        env_kwargs["wall_tex_randomize"] = True
    if getattr(args, "randomize_floor_tex", False):
        env_kwargs["floor_tex_randomize"] = True
    # Randomize spawning boxes/balls
    if getattr(args, "box_and_ball", False):
        env_kwargs["box_and_ball"] = True

    # Map supported custom kwargs
    if args.box_speed_scale is not None:
        env_kwargs["box_speed_scale"] = args.box_speed_scale
    if args.box_allow_overlap:
        env_kwargs["box_allow_overlap"] = True
    if args.agent_box_allow_overlap:
        env_kwargs["agent_box_allow_overlap"] = True
    if args.box_random_orientation:
        env_kwargs["box_random_orientation"] = True
    if args.grid_mode:
        env_kwargs["grid_mode"] = True
        env_kwargs["grid_vel_min"] = int(args.grid_vel_min)
        env_kwargs["grid_vel_max"] = int(args.grid_vel_max)
        if getattr(args, "grid_cardinal_only", False):
            env_kwargs["grid_cardinal_only"] = True
    # Block count stochasticity and color palette controls (MovingBlockWorld)
    if getattr(args, "num_blocks", None) is not None:
        env_kwargs["num_blocks"] = int(args.num_blocks)
    if getattr(args, "num_blocks_min", None) is not None and getattr(args, "num_blocks_max", None) is not None:
        # Defer sampling to env.reset by passing a random value each build
        import random as _py_random
        env_kwargs["num_blocks"] = int(_py_random.randint(int(args.num_blocks_min), int(args.num_blocks_max)))
    if getattr(args, "ensure_base_palette", False):
        env_kwargs["ensure_base_palette"] = True
    if getattr(args, "blocks_static", False):
        env_kwargs["blocks_static"] = True
    if getattr(args, "block_torus_wrap", False):
        env_kwargs["block_torus_wrap"] = True
    if getattr(args, "spawn_wall_buffer", None) is not None:
        env_kwargs["spawn_wall_buffer"] = float(args.spawn_wall_buffer)
    # Uniform block sizing controls (MovingBlockWorld)
    if getattr(args, "block_size_xy", None) is not None:
        env_kwargs["block_size_xy"] = float(args.block_size_xy)
    if getattr(args, "block_height", None) is not None:
        env_kwargs["block_height"] = float(args.block_height)
    # Agent spawn control: center start
    if getattr(args, "agent_center_start", False):
        env_kwargs["agent_center_start"] = True
    if getattr(args, "num_static_objects", 0) > 0:
        env_kwargs["num_static_objects"] = int(args.num_static_objects)
        env_kwargs["static_object_meshes"] = [
            name.strip()
            for name in str(args.static_object_meshes).split(",")
            if name.strip()
        ]
        env_kwargs["static_object_spacing"] = float(args.static_object_spacing)

    # Build params so first reset uses them
    params = None
    if args.turn_step_deg is not None or args.forward_step is not None:
        params = DEFAULT_PARAMS.no_random()
        if args.turn_step_deg is not None:
            v = float(args.turn_step_deg)
            params.set("turn_step", v, v, v)
        if args.forward_step is not None:
            v = float(args.forward_step)
            params.set("forward_step", v, v, v)
    # Camera vertical field of view (degrees)
    if getattr(args, "cam_fov_y", None) is not None:
        if params is None:
            params = DEFAULT_PARAMS.copy()
        v = float(args.cam_fov_y)
        params.set("cam_fov_y", v, v, v)
    # Even lighting: force ambient 1, diffuse 0 regardless of domain rand
    if getattr(args, "even_lighting", False):
        if params is None:
            params = DEFAULT_PARAMS.copy()
        params.set("light_ambient", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
        params.set("light_color", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    if params is not None:
        env_kwargs["params"] = params

    env = gym.make(args.env_name, **env_kwargs)

    # Domain randomization and time limit controls (like manual_control)
    env_unwrapped = env.unwrapped
    if args.no_time_limit:
        env_unwrapped.max_episode_steps = np.inf
    if args.domain_rand:
        env_unwrapped.domain_rand = True
    if args.heading_zero:
        # Will be applied after first reset
        pass
    return env


class BackAndForthPolicy:
    """Move forward in a straight line for segment_len steps, then turn around (left,left), repeat."""

    def __init__(self, segment_len: int = 40):
        assert segment_len >= 1
        self.segment_len = int(segment_len)
        self.cycle_len = self.segment_len + 2

    def action(self, step_idx: int) -> int:
        pos = step_idx % self.cycle_len
        if pos < self.segment_len:
            return 2  # move_forward
        elif pos == self.segment_len or pos == self.segment_len + 1:
            return 0  # turn_left
        return 2


class BiasedRandomPolicy:
    """Biased random exploration that prefers moving forward, avoids walls, and turns when needed.

    Knobs:
      - forward_prob: probability of attempting to move forward when safe
      - turn_left_weight / turn_right_weight: relative weights when choosing a turn
      - wall_buffer: keep at least this many meters from walls; turn away when too close
      - avoid_turning_into_walls: if True, when turning, prefer direction that increases distance to walls
    """

    def __init__(
        self,
        env: gym.Env,
        forward_prob: float = 0.8,
        turn_left_weight: float = 1.0,
        turn_right_weight: float = 1.0,
        wall_buffer: float = 1.5,
        avoid_turning_into_walls: bool = True,
        lookahead_mult: float = 2.0,
    ):
        self.env = env.unwrapped
        self.rng = self.env.np_random
        self.forward_prob = float(forward_prob)
        self.turn_left_weight = float(turn_left_weight)
        self.turn_right_weight = float(turn_right_weight)
        self.wall_buffer = float(wall_buffer)
        self.avoid_turning_into_walls = bool(avoid_turning_into_walls)
        self.lookahead_mult = float(lookahead_mult)
        # Stuck mitigation state
        self._last_pos = None
        self._prev_action = None
        self._turn_streak = 0
        self._prefer_forward_next = False  # after a turn, attempt one forward if safe
        self._last_turn_dir = 0  # +1 for left, -1 for right, 0 none

    def _dist_to_walls(self, pos: np.ndarray) -> float:
        x, _, z = pos
        return min(
            x - self.env.min_x,
            self.env.max_x - x,
            z - self.env.min_z,
            self.env.max_z - z,
        )

    def _ahead_pos(self, pos: np.ndarray, dir_rad: float, dist: float) -> np.ndarray:
        dx = math.cos(dir_rad) * dist
        dz = -math.sin(dir_rad) * dist
        nxt = pos.copy()
        nxt[0] += dx
        nxt[2] += dz
        return nxt

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        agent = self.env.agent
        fwd_step = float(self.env.max_forward_step)
        lookahead = fwd_step * self.lookahead_mult

        # Forward candidate (one step)
        next_pos = self._ahead_pos(agent.pos, agent.dir, fwd_step)
        forward_collides = bool(self.env.intersect(agent, next_pos, agent.radius))

        def turn_dir_score(turn_sign: int) -> float:
            # turn_sign: +1 left, -1 right
            turn_step_deg = self.env.params.get_max("turn_step")
            turn_step_rad = float(turn_step_deg) * math.pi / 180.0
            new_dir = agent.dir + (turn_step_rad if turn_sign > 0 else -turn_step_rad)
            ahead2 = self._ahead_pos(agent.pos, new_dir, lookahead)
            return self._dist_to_walls(ahead2)

        # If forward would collide, choose a turn (prefer direction with more clearance)
        if forward_collides:
            left_score = turn_dir_score(+1)
            right_score = turn_dir_score(-1)
            if self.avoid_turning_into_walls and (left_score != right_score):
                return a.turn_left if left_score > right_score else a.turn_right
            probs = np.array([self.turn_left_weight, self.turn_right_weight], dtype=float)
            probs = probs / probs.sum()
            return a.turn_left if self.rng.random() < probs[0] else a.turn_right

        # Otherwise: move forward with probability, else turn (optionally away from walls)
        if self.rng.random() < self.forward_prob:
            return a.move_forward

        if self.avoid_turning_into_walls:
            left_score = turn_dir_score(+1)
            right_score = turn_dir_score(-1)
            if left_score != right_score:
                return a.turn_left if left_score > right_score else a.turn_right

        probs = np.array([self.turn_left_weight, self.turn_right_weight], dtype=float)
        probs = probs / probs.sum()
        return a.turn_left if self.rng.random() < probs[0] else a.turn_right


class CenterRotatePolicy:
    """
    Rotation experiment policy.
    Each step choose uniformly among {turn_left(0), turn_right(1), NOOP(4)}.

    Dataset convention: action id 4 is used as NOOP. In-env, id 4 is "pickup";
    set --forward-step 0 to make it have no effect.
    """

    def __init__(self, env: gym.Env):
        self.env = env.unwrapped
        self.rng = self.env.np_random

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        r = int(self.rng.integers(0, 3))  # 0,1,2 -> left,right,noop
        if r == 0:
            return a.turn_left
        if r == 1:
            return a.turn_right
        return a.do_nothing  # id 4 used as NOOP in datasets


class DoNothingPolicy:
    """
    action id 4 is used as noop
    Does nothing, just stands there.
    """

    def __init__(self, env: gym.Env):
        self.env = env.unwrapped

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        return a.do_nothing


class BlockMoverPolicy:
    """Seeded, collision-aware pickup/carry/drop policy for fixed-step motion.

    BFS starts at the true pose, not at a room-aligned grid point. Plans are
    cached, but each next action and its observed result are checked again.
    Static boxes, 90-degree turns, and no grid snapping are the intended setup.
    """

    def __init__(self, env: gym.Env):
        self.env = env.unwrapped
        self.rng = self.env.np_random
        self.env.agent_box_allow_overlap = False
        self.env.box_allow_overlap = False
        self.fwd_step = float(self.env.params.sample(None, "forward_step"))
        self.turn_step_rad = math.radians(float(self.env.params.sample(None, "turn_step")))
        self.drift = float(self.env.params.sample(None, "forward_drift"))
        self.phase = "select_block"
        self.block: Optional[Box] = None
        self.target_pos: Optional[tuple] = None
        self.approach_pose: Optional[tuple] = None
        self.plan_actions: list[int] = []
        self._plan_poses = []
        self._pending = None
        self._source_pos = None
        self._carry_start = None
        self._carry_agent_start = None
        self._last_block = None
        self._rejected = {}
        self._retry_at = 0
        self._max_nodes = 12000

    def _pose(self):
        agent = self.env.agent  # The multi-agent runner rebinds this per policy.
        return (float(agent.pos[0]), float(agent.pos[2]), float(agent.dir))

    @staticmethod
    def _key(pose):
        x, z, heading = pose
        # Rounding merges floating-point noise only; it never moves a BFS node.
        return (round(x, 6), round(z, 6), round(math.degrees(heading), 6) % 360)

    @staticmethod
    def _same_pose(left, right):
        angle = (left[2] - right[2] + math.pi) % (2 * math.pi) - math.pi
        return math.hypot(left[0] - right[0], left[1] - right[1]) < 1e-5 and abs(angle) < 1e-5

    def _probe(self, pose, carrying, action, candidates=()):
        """Query a hypothetical pose, restoring all touched state on every exit.

        Use the actual movement methods: swept motion tests the agent against
        the box's OLD position, while turns test only the new carry position.
        Ignoring the carried box, or moving it before the sweep, is not equivalent.
        No step, rendering, parameter sampling, or world-time update occurs here.
        """
        agent = self.env.agent
        a = self.env.actions
        old_pos, old_dir, old_carrying = agent.pos, agent.dir, agent.carrying
        old_pose = self._pose()
        if carrying is not None:
            box_pos, box_dir = carrying.pos, carrying.dir
        try:
            agent.pos = old_pos.copy()
            agent.pos[0], agent.pos[2], agent.dir = pose
            agent.carrying = carrying
            if carrying is not None:
                carrying.pos = (
                    box_pos.copy() if self._same_pose(pose, old_pose)
                    else self.env._get_carry_pos(agent.pos, carrying, agent=agent)
                )
                carrying.dir = agent.dir

            if action == a.pickup:
                test_pos = agent.pos + agent.dir_vec * (1.5 * agent.radius)
                ent = self.env.intersect(agent, test_pos, 1.2 * agent.radius)
                if not isinstance(ent, Box) or ent not in candidates or ent.is_static:
                    return None
                if self.env.intersect(agent, agent.pos, agent.radius):
                    return None
                carry_pos = self.env._get_carry_pos(agent.pos, ent, agent=agent)
                if self.env.intersect(ent, carry_pos, ent.radius):
                    return None
                return ent

            if action == a.drop:
                if carrying is None:
                    return None
                # Drop acts on the existing box position, not an arbitrary target.
                pos = carrying.pos.copy()
                pos[1] = 0.0
                if self.env.intersect(agent, agent.pos, agent.radius):
                    return None
                if self.env.intersect(carrying, pos, carrying.radius):
                    return None
                return (float(pos[0]), float(pos[2]))

            if action in (a.move_forward, a.move_back):
                distance = self.fwd_step if action == a.move_forward else -self.fwd_step
                ok = self.env.move_agent(distance, self.drift, agent=agent)
            else:
                angle = math.degrees(self.turn_step_rad)
                ok = self.env.turn_agent(angle if action == a.turn_left else -angle, agent=agent)
            return self._pose() if ok else None
        finally:
            agent.pos, agent.dir, agent.carrying = old_pos, old_dir, old_carrying
            if carrying is not None:
                carrying.pos, carrying.dir = box_pos, box_dir

    def _available_blocks(self):
        held = {agent.carrying for agent in self.env.agents if agent.carrying is not None}
        return [ent for ent in self.env.entities
                if isinstance(ent, Box) and not ent.is_static and ent not in held]

    def _far_enough(self, pos, pose):
        # Neither the pickup offset nor a turn in place counts as transport.
        origins = ((pos, self._source_pos), (pos, self._carry_start),
                   (pose, self._carry_agent_start))
        return all(origin is not None and math.hypot(point[0] - origin[0], point[1] - origin[1]) >= 2.0
                   for point, origin in origins)

    def _search(self, carrying, candidates):
        from collections import deque

        a = self.env.actions
        start = self._pose()
        start_key = self._key(start)
        queue = deque([start_key])
        poses = {start_key: start}
        parents = {start_key: None}
        goals = []
        drop_positions = set()
        actions = (a.move_forward, a.turn_left, a.turn_right, a.move_back)
        expanded = 0
        while queue and expanded < self._max_nodes:
            key = queue.popleft()
            pose = poses[key]
            expanded += 1
            if carrying is None:
                goal = self._probe(pose, None, a.pickup, candidates)
                if goal is not None and (goal, key) not in self._rejected:
                    goals.append((key, goal))
                    break
            else:
                goal = self._probe(pose, carrying, a.drop)
                if goal is not None and self._far_enough(goal, pose):
                    location = (round(goal[0], 6), round(goal[1], 6))
                    if location not in drop_positions:
                        drop_positions.add(location)
                        goals.append((key, goal))
                    # Random choice from a bounded set of reachable drop sites,
                    # rather than repeated searches for arbitrary empty points.
                    if len(goals) >= 32:
                        break
            for act in actions:
                next_pose = self._probe(pose, carrying, act)
                if next_pose is None:
                    continue
                x, z, _ = next_pose
                if not (self.env.min_x <= x <= self.env.max_x and self.env.min_z <= z <= self.env.max_z):
                    continue
                next_key = self._key(next_pose)
                if next_key in parents or len(parents) >= self._max_nodes:
                    continue
                poses[next_key] = next_pose
                parents[next_key] = (key, int(act))
                queue.append(next_key)
        if not goals:
            return False
        key, goal = goals[0] if carrying is None else goals[int(self.rng.integers(len(goals)))]
        final_pose = poses[key]
        plan, path = [], []
        while parents[key] is not None:
            previous, act = parents[key]
            plan.append(act)
            path.append(poses[key])
            key = previous
        self.plan_actions = plan[::-1]
        self._plan_poses = path[::-1]
        if carrying is None:
            self.block = goal
            self.approach_pose = final_pose
            self.phase = "move_to_block"
        else:
            self.target_pos = goal
            self.phase = "move_to_target"
        return True

    def _clear_plan(self):
        self.plan_actions = []
        self._plan_poses = []
        self.target_pos = None
        self.approach_pose = None
        self.phase = "plan_to_target" if self.env.agent.carrying is not None else "select_block"

    def _observe_result(self, step_idx):
        if self._pending is None:
            return
        act, expected_pose, expected_box = self._pending
        self._pending = None
        a = self.env.actions
        carrying = self.env.agent.carrying
        if act == a.pickup:
            self._clear_plan()
            if carrying is expected_box:
                self._carry_start = (float(carrying.pos[0]), float(carrying.pos[2]))
                self._carry_agent_start = self._pose()[:2]
            else:
                # A failed pickup must trigger a new approach, not repeated pickup.
                self._rejected[(expected_box, self._key(expected_pose))] = step_idx + 32
                self.block = None
        elif act == a.drop:
            self._clear_plan()
            if carrying is None:
                self._last_block = expected_box
                self.block = None
                self._source_pos = self._carry_start = self._carry_agent_start = None
        elif carrying is not expected_box or not self._same_pose(self._pose(), expected_pose):
            self._clear_plan()

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        agent = self.env.agent
        self.env.agent_box_allow_overlap = False
        self.env.box_allow_overlap = False
        self._observe_result(step_idx)
        self._rejected = {key: until for key, until in self._rejected.items() if until > step_idx}
        carrying = agent.carrying
        if carrying is not None and not isinstance(carrying, Box):
            # Do not manipulate non-box objects, even if another controller picked one up.
            self._clear_plan()
            return int(a.do_nothing)
        if carrying is not None and (self.block is not carrying or self._carry_start is None):
            self._clear_plan()
            self.block = carrying
            self._source_pos = self._carry_start = (float(carrying.pos[0]), float(carrying.pos[2]))
            self._carry_agent_start = self._pose()[:2]
        if carrying is None and self.phase in ("plan_to_target", "move_to_target", "drop"):
            self._clear_plan()
            self.block = None
            self._source_pos = self._carry_start = self._carry_agent_start = None
        if step_idx < self._retry_at:
            return int(a.do_nothing)

        # At most one search per call; a normal execution step only probes its
        # next action. Failed full searches have a cooldown instead of running
        # thousands of collision queries again on every frame.
        if self.phase in ("select_block", "plan_to_target"):
            candidates = self._available_blocks() if carrying is None else []
            if len(candidates) > 1 and self._last_block in candidates:
                candidates.remove(self._last_block)
            if (carrying is None and not candidates) or not self._search(carrying, candidates):
                self._retry_at = step_idx + 16
                self._last_block = None
                return int(a.do_nothing)

        if carrying is None and self.block not in self._available_blocks():
            self._clear_plan()
            return int(a.do_nothing)
        if self.plan_actions:
            act = self.plan_actions[0]
            predicted = self._probe(self._pose(), carrying, act)
            if predicted is None or not self._same_pose(predicted, self._plan_poses[0]):
                self._clear_plan()
                return int(a.do_nothing)
            self.plan_actions.pop(0)
            self._plan_poses.pop(0)
            self._pending = (act, predicted, carrying)
            return int(act)

        if carrying is None:
            pose = self._pose()
            if self._probe(pose, None, a.pickup, [self.block]) is not self.block:
                self._clear_plan()
                return int(a.do_nothing)
            self._source_pos = (float(self.block.pos[0]), float(self.block.pos[2]))
            self.phase = "pickup"
            self._pending = (a.pickup, pose, self.block)
            return int(a.pickup)

        drop_pos = self._probe(self._pose(), carrying, a.drop)
        if (drop_pos is None or not self._far_enough(drop_pos, self._pose()) or self.target_pos is None
                or math.hypot(drop_pos[0] - self.target_pos[0], drop_pos[1] - self.target_pos[1]) > 1e-5):
            self._clear_plan()
            return int(a.do_nothing)
        self.phase = "drop"
        self._pending = (a.drop, self._pose(), carrying)
        return int(a.drop)



class EdgePlusPolicy:
    """
    Cycle between the centers of the four room edges (N, E, S, W).
    At each edge center, face inward toward the room center and pause for
    a fixed number of steps by emitting NOOP (dataset action id 4 -> env.pickup).

    Navigation between edges is a simple turn-then-forward controller that
    moves toward the next edge center, passing through the room center.
    """

    def __init__(self, env: gym.Env, observe_steps: int = 5):
        self.env = env.unwrapped
        self.rng = self.env.np_random
        self.observe_steps = int(max(0, observe_steps))

        # Room geometry
        self.cx = float((self.env.min_x + self.env.max_x) * 0.5)
        self.cz = float((self.env.min_z + self.env.max_z) * 0.5)
        wall_buf = float(getattr(self.env, "spawn_wall_buffer", 1.0))

        # Edge centers: N (min_z), E (max_x), S (max_z), W (min_x)
        self.edge_points = [
            (self.cx, self.env.min_z + wall_buf),
            (self.env.max_x - wall_buf, self.cz),
            (self.cx, self.env.max_z - wall_buf),
            (self.env.min_x + wall_buf, self.cz),
        ]

        # Controller params
        turn_step_deg = float(self.env.params.get_max("turn_step"))
        self.turn_step_rad = turn_step_deg * math.pi / 180.0
        fwd_step = float(self.env.max_forward_step)
        self.reach_eps = max(0.05, 0.5 * fwd_step)

        # State machine: always route via center, turns only at center/edge
        self.current_idx = self._choose_start_edge_index()
        self.target_idx = None  # chosen randomly when leaving center
        # align_inward -> observe_edge -> align_to_center -> forward_to_center -> align_to_edge -> forward_to_edge
        self.phase = "align_inward"
        self.observe_remaining = self.observe_steps

        # Snap start to the chosen edge center if it's free; keep current heading
        self._try_snap_to_edge(self.current_idx)

    def _wrap(self, a: float) -> float:
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _dir_to(self, x: float, z: float) -> float:
        # Inverse of ahead mapping: dir -> (dx, dz) = (cos(dir), -sin(dir))
        dx = x - float(self.env.agent.pos[0])
        dz = z - float(self.env.agent.pos[2])
        return math.atan2(-dz, dx)

    def _desired_dir_from_delta(self, dx: float, dz: float) -> float:
        return math.atan2(-dz, dx)

    def _is_pos_free(self, x: float, z: float) -> bool:
        agent = self.env.agent
        pos = agent.pos.copy()
        pos[0] = float(x)
        pos[2] = float(z)
        return not bool(self.env.intersect(agent, pos, agent.radius))

    def _set_agent_pose(self, x: float, z: float, dir_rad: float):
        self.env.agent.pos[0] = float(x)
        self.env.agent.pos[2] = float(z)
        self.env.agent.dir = float(self._wrap(dir_rad))

    def _choose_start_edge_index(self) -> int:
        # Choose nearest edge center to current spawn
        ax, az = float(self.env.agent.pos[0]), float(self.env.agent.pos[2])
        dists = []
        for i, (x, z) in enumerate(self.edge_points):
            d = (x - ax) ** 2 + (z - az) ** 2
            dists.append((d, i))
        dists.sort()
        return dists[0][1]

    def _try_snap_to_edge(self, idx: int):
        # Try selected edge; if blocked, try others in order of increasing distance
        ax, az = float(self.env.agent.pos[0]), float(self.env.agent.pos[2])
        candidates = []
        for i, (x, z) in enumerate(self.edge_points):
            d = (x - ax) ** 2 + (z - az) ** 2
            candidates.append((d, i, x, z))
        candidates.sort()
        for _, i, x, z in candidates:
            if self._is_pos_free(x, z):
                # Keep current heading; do not rotate directly
                self._set_agent_pose(x, z, self.env.agent.dir)
                self.current_idx = i
                return
        # If all blocked, keep current spawn; do nothing

    def _desired_inward_dir(self) -> float:
        x, z = float(self.env.agent.pos[0]), float(self.env.agent.pos[2])
        return math.atan2(-(self.cz - z), (self.cx - x))

    def _next_idx(self) -> int:
        # Visit edges in order N -> E -> S -> W -> ...
        return (self.current_idx + 1) % 4

    def _choose_next_edge_random(self) -> int:
        candidates = [0, 1, 2, 3]
        try:
            candidates.remove(self.current_idx)
        except ValueError:
            pass
        j = int(self.rng.integers(0, len(candidates)))
        return int(candidates[j])

    def _turn_toward(self, desired: float) -> Optional[int]:
        """Single-step heading alignment toward desired; returns turn action or None if aligned."""
        a = self.env.actions
        curr = float(self.env.agent.dir)
        err = abs(self._wrap(desired - curr))
        if err <= self.turn_step_rad * 0.5:
            return None
        left_err = abs(self._wrap(desired - (curr + self.turn_step_rad)))
        right_err = abs(self._wrap(desired - (curr - self.turn_step_rad)))
        return a.turn_left if left_err <= right_err else a.turn_right

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        agent = self.env.agent
        ax, az = float(agent.pos[0]), float(agent.pos[2])

        if self.phase == "align_inward":
            desired = self._desired_inward_dir()
            turn = self._turn_toward(desired)
            if turn is not None:
                return turn
            self.phase = "observe_edge"
            return a.do_nothing

        if self.phase == "observe_edge":
            if self.observe_remaining > 0:
                self.observe_remaining -= 1
                return a.do_nothing
            # proceed to center route
            self.phase = "align_to_center"

        if self.phase == "align_to_center":
            desired = self._dir_to(self.cx, self.cz)
            turn = self._turn_toward(desired)
            if turn is not None:
                return turn
            self.phase = "forward_to_center"
            return a.do_nothing

        if self.phase == "forward_to_center":
            dx, dz = (self.cx - ax), (self.cz - az)
            dist = math.hypot(dx, dz)
            if dist <= self.reach_eps:
                # snap to exact center and proceed to align toward next edge
                self._set_agent_pose(self.cx, self.cz, agent.dir)
                self.phase = "align_to_edge"
                return a.do_nothing
            # drive straight; if blocked by dynamic obstacle, wait
            fwd_step = float(self.env.max_forward_step)
            ahead_x = ax + math.cos(float(agent.dir)) * fwd_step
            ahead_z = az - math.sin(float(agent.dir)) * fwd_step
            if self._is_pos_free(ahead_x, ahead_z):
                return a.move_forward
            return a.do_nothing

        if self.phase == "align_to_edge":
            if self.target_idx is None:
                self.target_idx = self._choose_next_edge_random()
            tx, tz = self.edge_points[self.target_idx]
            desired = self._dir_to(tx, tz)
            turn = self._turn_toward(desired)
            if turn is not None:
                return turn
            self.phase = "forward_to_edge"
            return a.do_nothing

        if self.phase == "forward_to_edge":
            tx, tz = self.edge_points[self.target_idx]
            dx, dz = (tx - ax), (tz - az)
            dist = math.hypot(dx, dz)
            if dist <= self.reach_eps:
                # snap to edge, then align inward using discrete turns
                self._set_agent_pose(tx, tz, agent.dir)
                self.current_idx = self.target_idx
                self.target_idx = None  # defer next choice to align_to_edge
                self.phase = "align_inward"
                self.observe_remaining = self.observe_steps
                return a.do_nothing
            fwd_step = float(self.env.max_forward_step)
            ahead_x = ax + math.cos(float(agent.dir)) * fwd_step
            ahead_z = az - math.sin(float(agent.dir)) * fwd_step
            if self._is_pos_free(ahead_x, ahead_z):
                return a.move_forward
            return a.do_nothing

        # fallback
        return a.do_nothing


class PeekabooMotionPolicy:
    """
    Edge-visiting controller like EdgePlus, but at each edge:
      - Align inward, observe for observe_inward_steps
      - Align outward (toward wall), observe for observe_outward_steps
      - Align to center, move to center; align to next edge, move to edge; repeat
    """

    def __init__(self, env: gym.Env, observe_inward_steps: int = 5, observe_outward_steps: int = 20):
        self.env = env.unwrapped
        self.rng = self.env.np_random
        self.observe_inward_steps = int(max(0, observe_inward_steps))
        self.observe_outward_steps = int(max(0, observe_outward_steps))

        # Room geometry
        self.cx = float((self.env.min_x + self.env.max_x) * 0.5)
        self.cz = float((self.env.min_z + self.env.max_z) * 0.5)
        wall_buf = float(getattr(self.env, "spawn_wall_buffer", 1.0))

        # Edge centers: N (min_z), E (max_x), S (max_z), W (min_x)
        self.edge_points = [
            (self.cx, self.env.min_z + wall_buf),
            (self.env.max_x - wall_buf, self.cz),
            (self.cx, self.env.max_z - wall_buf),
            (self.env.min_x + wall_buf, self.cz),
        ]

        # Controller params
        turn_step_deg = float(self.env.params.get_max("turn_step"))
        self.turn_step_rad = turn_step_deg * math.pi / 180.0
        fwd_step = float(self.env.max_forward_step)
        self.reach_eps = max(0.05, 0.5 * fwd_step)

        # State
        self.current_idx = self._choose_start_edge_index()
        self.target_idx = None
        # align_inward -> observe_inward -> align_outward -> observe_outward -> align_to_center -> forward_to_center -> align_to_edge -> forward_to_edge
        self.phase = "align_inward"
        self.observe_remaining = self.observe_inward_steps
        self._try_snap_to_edge(self.current_idx)

    def _wrap(self, a: float) -> float:
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _dir_to(self, x: float, z: float) -> float:
        dx = x - float(self.env.agent.pos[0])
        dz = z - float(self.env.agent.pos[2])
        return math.atan2(-dz, dx)

    def _is_pos_free(self, x: float, z: float) -> bool:
        agent = self.env.agent
        pos = agent.pos.copy()
        pos[0] = float(x)
        pos[2] = float(z)
        return not bool(self.env.intersect(agent, pos, agent.radius))

    def _set_agent_pose(self, x: float, z: float, dir_rad: float):
        self.env.agent.pos[0] = float(x)
        self.env.agent.pos[2] = float(z)
        self.env.agent.dir = float(self._wrap(dir_rad))

    def _try_snap_to_edge(self, idx: int):
        ax, az = float(self.env.agent.pos[0]), float(self.env.agent.pos[2])
        candidates = []
        for i, (x, z) in enumerate(self.edge_points):
            d = (x - ax) ** 2 + (z - az) ** 2
            candidates.append((d, i, x, z))
        candidates.sort()
        for _, i, x, z in candidates:
            if self._is_pos_free(x, z):
                self._set_agent_pose(x, z, self.env.agent.dir)
                self.current_idx = i
                return

    def _choose_start_edge_index(self) -> int:
        ax, az = float(self.env.agent.pos[0]), float(self.env.agent.pos[2])
        dists = []
        for i, (x, z) in enumerate(self.edge_points):
            d = (x - ax) ** 2 + (z - az) ** 2
            dists.append((d, i))
        dists.sort()
        return dists[0][1]

    def _turn_toward(self, desired: float) -> Optional[int]:
        a = self.env.actions
        curr = float(self.env.agent.dir)
        err = abs(self._wrap(desired - curr))
        if err <= self.turn_step_rad * 0.5:
            return None
        left_err = abs(self._wrap(desired - (curr + self.turn_step_rad)))
        right_err = abs(self._wrap(desired - (curr - self.turn_step_rad)))
        return a.turn_left if left_err <= right_err else a.turn_right

    def _desired_inward_dir(self) -> float:
        x, z = float(self.env.agent.pos[0]), float(self.env.agent.pos[2])
        return math.atan2(-(self.cz - z), (self.cx - x))

    def _next_idx(self) -> int:
        return (self.current_idx + 1) % 4

    def _choose_next_edge_random(self) -> int:
        candidates = [0, 1, 2, 3]
        try:
            candidates.remove(self.current_idx)
        except ValueError:
            pass
        j = int(self.rng.integers(0, len(candidates)))
        return int(candidates[j])

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        agent = self.env.agent
        ax, az = float(agent.pos[0]), float(agent.pos[2])

        if self.phase == "align_inward":
            desired = self._desired_inward_dir()
            turn = self._turn_toward(desired)
            if turn is not None:
                return turn
            self.phase = "observe_inward"
            self.observe_remaining = self.observe_inward_steps
            return a.do_nothing

        if self.phase == "observe_inward":
            if self.observe_remaining > 0:
                self.observe_remaining -= 1
                return a.do_nothing
            self.phase = "align_outward"

        if self.phase == "align_outward":
            inward = self._desired_inward_dir()
            desired = self._wrap(inward + math.pi)
            turn = self._turn_toward(desired)
            if turn is not None:
                return turn
            self.phase = "observe_outward"
            self.observe_remaining = self.observe_outward_steps
            return a.do_nothing

        if self.phase == "observe_outward":
            if self.observe_remaining > 0:
                self.observe_remaining -= 1
                return a.do_nothing
            self.phase = "align_to_center"

        if self.phase == "align_to_center":
            desired = self._dir_to(self.cx, self.cz)
            turn = self._turn_toward(desired)
            if turn is not None:
                return turn
            self.phase = "forward_to_center"
            return a.do_nothing

        if self.phase == "forward_to_center":
            dx, dz = (self.cx - ax), (self.cz - az)
            dist = math.hypot(dx, dz)
            if dist <= self.reach_eps:
                self._set_agent_pose(self.cx, self.cz, agent.dir)
                self.phase = "align_to_edge"
                return a.do_nothing
            fwd_step = float(self.env.max_forward_step)
            ahead_x = ax + math.cos(float(agent.dir)) * fwd_step
            ahead_z = az - math.sin(float(agent.dir)) * fwd_step
            if self._is_pos_free(ahead_x, ahead_z):
                return a.move_forward
            return a.do_nothing

        if self.phase == "align_to_edge":
            if self.target_idx is None:
                self.target_idx = self._choose_next_edge_random()
            tx, tz = self.edge_points[self.target_idx]
            desired = self._dir_to(tx, tz)
            turn = self._turn_toward(desired)
            if turn is not None:
                return turn
            self.phase = "forward_to_edge"
            return a.do_nothing

        if self.phase == "forward_to_edge":
            tx, tz = self.edge_points[self.target_idx]
            dx, dz = (tx - ax), (tz - az)
            dist = math.hypot(dx, dz)
            if dist <= self.reach_eps:
                self._set_agent_pose(tx, tz, agent.dir)
                self.current_idx = self.target_idx
                self.target_idx = None
                self.phase = "align_inward"
                self.observe_remaining = self.observe_inward_steps
                return a.do_nothing
            fwd_step = float(self.env.max_forward_step)
            ahead_x = ax + math.cos(float(agent.dir)) * fwd_step
            ahead_z = az - math.sin(float(agent.dir)) * fwd_step
            if self._is_pos_free(ahead_x, ahead_z):
                return a.move_forward
            return a.do_nothing

        return a.do_nothing

class PeeakbooPolicy:
    """
    Stationary: spawn at the midpoint of a random wall, then alternate:
      - align inward to room, NOOP for observe_steps
      - align outward toward the wall, NOOP for observe_steps
    Repeats indefinitely; emits only NOOP except for discrete turns to align.
    """

    def __init__(self, env: gym.Env, observe_steps: int = 70):
        self.env = env.unwrapped
        self.rng = self.env.np_random
        self.observe_steps = int(max(0, observe_steps))

        # Room geometry
        self.cx = float((self.env.min_x + self.env.max_x) * 0.5)
        self.cz = float((self.env.min_z + self.env.max_z) * 0.5)
        wall_buf = float(getattr(self.env, "spawn_wall_buffer", 1.0))

        # Wall midpoints (N, E, S, W)
        self.wall_points = [
            (self.cx, self.env.min_z + wall_buf),
            (self.env.max_x - wall_buf, self.cz),
            (self.cx, self.env.max_z - wall_buf),
            (self.env.min_x + wall_buf, self.cz),
        ]

        # Controller params
        turn_step_deg = float(self.env.params.get_max("turn_step"))
        self.turn_step_rad = turn_step_deg * math.pi / 180.0

        # Choose a wall midpoint that is free, preferring nearest to current
        self._try_snap_to_random_wall()
        # Start aligned inward
        self.phase = "align_inward"
        self.observe_remaining = self.observe_steps

    def _wrap(self, a: float) -> float:
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _dir_to(self, x: float, z: float) -> float:
        ax = float(self.env.agent.pos[0])
        az = float(self.env.agent.pos[2])
        dx = x - ax
        dz = z - az
        return math.atan2(-dz, dx)

    def _is_pos_free(self, x: float, z: float) -> bool:
        agent = self.env.agent
        pos = agent.pos.copy()
        pos[0] = float(x)
        pos[2] = float(z)
        return not bool(self.env.intersect(agent, pos, agent.radius))

    def _set_agent_pose(self, x: float, z: float, dir_rad: float):
        self.env.agent.pos[0] = float(x)
        self.env.agent.pos[2] = float(z)
        self.env.agent.dir = float(self._wrap(dir_rad))

    def _try_snap_to_random_wall(self):
        # order by distance to current, then pick the first free; if none free, keep current
        ax, az = float(self.env.agent.pos[0]), float(self.env.agent.pos[2])
        candidates = []
        for i, (x, z) in enumerate(self.wall_points):
            d = (x - ax) ** 2 + (z - az) ** 2
            candidates.append((d, i, x, z))
        candidates.sort()
        # optionally shuffle among equal distances using RNG
        for _, _, x, z in candidates:
            if self._is_pos_free(x, z):
                # keep current heading; alignment handled by phases
                self._set_agent_pose(x, z, self.env.agent.dir)
                return
        # otherwise, do nothing

    def _turn_toward(self, desired: float) -> Optional[int]:
        a = self.env.actions
        curr = float(self.env.agent.dir)
        err = abs(self._wrap(desired - curr))
        # Accept alignment if within half a turn step plus a tiny epsilon to avoid oscillations
        if err <= (self.turn_step_rad * 0.5 + 1e-3):
            return None
        left_err = abs(self._wrap(desired - (curr + self.turn_step_rad)))
        right_err = abs(self._wrap(desired - (curr - self.turn_step_rad)))
        return a.turn_left if left_err <= right_err else a.turn_right

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        # inward is toward center; outward is 180 degrees opposite
        inward_dir = self._dir_to(self.cx, self.cz)
        outward_dir = self._wrap(inward_dir + math.pi)

        if self.phase == "align_inward":
            turn = self._turn_toward(inward_dir)
            if turn is not None:
                return turn
            self.phase = "observe_inward"
            self.observe_remaining = self.observe_steps
            return a.do_nothing

        if self.phase == "observe_inward":
            if self.observe_remaining > 0:
                self.observe_remaining -= 1
                return a.do_nothing
            self.phase = "align_outward"
            return a.do_nothing

        if self.phase == "align_outward":
            turn = self._turn_toward(outward_dir)
            if turn is not None:
                return turn
            self.phase = "observe_outward"
            self.observe_remaining = self.observe_steps
            return a.do_nothing

        if self.phase == "observe_outward":
            if self.observe_remaining > 0:
                self.observe_remaining -= 1
                return a.do_nothing
            self.phase = "align_inward"
            return a.do_nothing

        return a.do_nothing

class BiasedWalkV2Policy:
    """
    Three-phase wall-biased exploration that cycles:
      0) On spawn, walk straight until hitting a wall
      1) "look": turn to face the room center and pause for observe_steps (NOOP)
      2) "wall crawl": pick left or right along the wall, move forward with probability forward_prob; when we decide to turn, align inward toward the room and transition to (3)
      3) "walk in room": move forward with probability forward_prob; when we decide to turn, make a discrete turn and then walk straight until we hit the wall; on wall impact, turn around and return to (1)

    Notes:
      - Uses env.max_forward_step and env.params.turn_step for discrete motions
      - NOOP is implemented as env.pickup action id
    """

    def __init__(self, env: gym.Env, forward_prob: float = 0.8, observe_steps: int = 5, debug: bool = False, debug_writer=None):
        self.env = env.unwrapped
        self.rng = self.env.np_random
        self.forward_prob = float(forward_prob)
        self.observe_steps = int(max(0, observe_steps))
        self.debug = bool(debug)
        self.debug_writer = debug_writer

        # Room center
        self.cx = float((self.env.min_x + self.env.max_x) * 0.5)
        self.cz = float((self.env.min_z + self.env.max_z) * 0.5)

        # Discrete turn step in radians
        turn_step_deg = float(self.env.params.get_max("turn_step"))
        self.turn_step_rad = turn_step_deg * math.pi / 180.0
        self.align_eps_rad = math.radians(5.0)

        # State machine
        self.phase = "spawn_to_wall"
        self.look_remaining = self.observe_steps
        self.crawl_sign = 0  # +1 for left, -1 for right
        self.target_dir = None

    def _dist_to_walls(self, pos: np.ndarray) -> float:
        x, _, z = pos
        return min(
            x - self.env.min_x,
            self.env.max_x - x,
            z - self.env.min_z,
            self.env.max_z - z,
        )

    def _wrap(self, a: float) -> float:
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _dir_to(self, x: float, z: float) -> float:
        ax = float(self.env.agent.pos[0])
        az = float(self.env.agent.pos[2])
        dx = x - ax
        dz = z - az
        return math.atan2(-dz, dx)

    def _ahead_pos(self, pos: np.ndarray, dir_rad: float, dist: float) -> np.ndarray:
        dx = math.cos(dir_rad) * dist
        dz = -math.sin(dir_rad) * dist
        nxt = pos.copy()
        nxt[0] += dx
        nxt[2] += dz
        return nxt

    def _forward_blocked(self) -> bool:
        agent = self.env.agent
        fwd_step = float(self.env.max_forward_step)
        # Consider possible lateral drifts that will be sampled at step-time.
        # We don't sample RNG here (to avoid advancing it); instead, we conservatively
        # require forward to be free for a small set of representative drift values.
        try:
            max_drift = float(abs(self.env.params.get_max("forward_drift")))
        except Exception:
            max_drift = 0.0
        # Representative drift candidates: center and extremes
        drift_candidates = [0.0]
        if max_drift > 0.0:
            drift_candidates.extend([-max_drift, max_drift])
        # Precompute heading vectors
        dir_rad = float(agent.dir)
        dx = math.cos(dir_rad)
        dz = -math.sin(dir_rad)
        # Right vector in XZ plane (rotate +90deg from forward)
        rx = -dz
        rz = dx
        for drift in drift_candidates:
            next_pos = agent.pos.copy()
            next_pos[0] += dx * fwd_step + rx * drift
            next_pos[2] += dz * fwd_step + rz * drift
            hit = self.env.intersect(agent, next_pos, agent.radius)
            if hit:
                return True
            # If carrying an entity, ensure carry position would also be collision-free
            carrying = getattr(agent, "carrying", None)
            if carrying is not None:
                try:
                    next_carry = self.env._get_carry_pos(next_pos, carrying)
                    if self.env.intersect(carrying, next_carry, carrying.radius):
                        return True
                except Exception:
                    # If for any reason we can't compute carry pose, be conservative
                    return True
        return False

    def _log(self, msg: str):
        if not self.debug:
            return
        if self.debug_writer is not None:
            self.debug_writer(msg)
        else:
            print(msg)

    def _turn_toward(self, desired: float) -> Optional[int]:
        a = self.env.actions
        curr = float(self.env.agent.dir)
        err = abs(self._wrap(desired - curr))
        if err <= (self.turn_step_rad * 0.5 + self.align_eps_rad):
            return None
        # choose left/right turn that reduces error
        left_err = abs(self._wrap(desired - (curr + self.turn_step_rad)))
        right_err = abs(self._wrap(desired - (curr - self.turn_step_rad)))
        return a.turn_left if left_err <= right_err else a.turn_right

    def action(self, step_idx: int) -> int:
        a = self.env.actions
        agent = self.env.agent
        # Optional debug snapshot
        fwd_blocked = self._forward_blocked()
        center_dir = self._dir_to(self.cx, self.cz)
        self._log(
            f"[BWv2] t={step_idx:04d} phase={self.phase} pos=({float(agent.pos[0]):.2f},{float(agent.pos[2]):.2f}) "
            f"dir={math.degrees(float(agent.dir))%360:.1f} deg center_dir={math.degrees(center_dir)%360:.1f} "
            f"fwd_blocked={int(fwd_blocked)} crawl_sign={self.crawl_sign}"
        )

        # 0) Spawn: go straight until we hit a wall
        if self.phase == "spawn_to_wall":
            if not self._forward_blocked():
                return a.move_forward
            self.phase = "look_align"
            self.look_remaining = self.observe_steps
            return a.do_nothing

        # 1) Look: face the center and pause
        if self.phase == "look_align":
            desired = self._dir_to(self.cx, self.cz)
            turn = self._turn_toward(desired)
            if turn is not None:
                self._log(f"[BWv2] action=turn ({'L' if turn==a.turn_left else 'R'}) in look_align")
                return turn
            self.phase = "look_observe"
            self.look_remaining = self.observe_steps
            self._log("[BWv2] action=NOOP enter look_observe")
            return a.do_nothing

        if self.phase == "look_observe":
            if self.look_remaining > 0:
                self.look_remaining -= 1
                return a.do_nothing
            # choose crawl side and align along wall (left/right relative to inward)
            self.crawl_sign = +1 if float(self.rng.random()) < 0.5 else -1
            self.phase = "wall_crawl_align"
            self._log("[BWv2] action=NOOP enter wall_crawl_align")
            return a.do_nothing

        # 2) Wall crawl
        if self.phase == "wall_crawl_align":
            center_dir = self._dir_to(self.cx, self.cz)
            desired = self._wrap(center_dir + (self.crawl_sign * (math.pi / 2.0)))
            # If we can step forward, treat as aligned (prevents corner oscillation)
            if not self._forward_blocked():
                self.phase = "wall_crawl_move"
                self._log("[BWv2] forward free in wall_crawl_align -> enter wall_crawl_move")
                return a.do_nothing
            turn = self._turn_toward(desired)
            if turn is not None:
                self._log(f"[BWv2] action=turn ({'L' if turn==a.turn_left else 'R'}) in wall_crawl_align")
                return turn
            self.phase = "wall_crawl_move"
            self._log("[BWv2] action=NOOP enter wall_crawl_move")
            return a.do_nothing

        if self.phase == "wall_crawl_move":
            # With forward_prob move along the wall; if blocked, turn to keep hugging
            if float(self.rng.random()) < self.forward_prob and not self._forward_blocked():
                self._log("[BWv2] action=forward along wall")
                return a.move_forward
            if self._forward_blocked():
                # left-hand rule: turn right; right-hand rule: turn left
                # Log predicted blockage after a single turn in each direction
                turn_step_rad = self.turn_step_rad
                curr_dir = float(agent.dir)
                # predict next forward blocked if we turn left/right once
                left_dir = curr_dir + turn_step_rad
                right_dir = curr_dir - turn_step_rad
                fwd_step = float(self.env.max_forward_step)
                left_next = self._ahead_pos(agent.pos, left_dir, fwd_step)
                right_next = self._ahead_pos(agent.pos, right_dir, fwd_step)
                left_blocked = bool(self.env.intersect(agent, left_next, agent.radius))
                right_blocked = bool(self.env.intersect(agent, right_next, agent.radius))
                self._log(f"[BWv2] corner: fwd_blocked=1 left_next_blocked={int(left_blocked)} right_next_blocked={int(right_blocked)}")
                act = a.turn_right if self.crawl_sign > 0 else a.turn_left
                self._log(f"[BWv2] action=turn ({'R' if act==a.turn_right else 'L'}) in corner")
                return act
            # decide to turn inward
            self.target_dir = self._dir_to(self.cx, self.cz)
            self.phase = "walk_room_align"
            self._log("[BWv2] action=NOOP enter walk_room_align")
            return a.do_nothing

        # 3) Walk in room
        if self.phase == "walk_room_align":
            turn = self._turn_toward(self.target_dir)
            if turn is not None:
                self._log(f"[BWv2] action=turn ({'L' if turn==a.turn_left else 'R'}) in walk_room_align")
                return turn
            self.phase = "walk_room_move"
            self._log("[BWv2] action=NOOP enter walk_room_move")
            return a.do_nothing

        if self.phase == "walk_room_move":
            if float(self.rng.random()) < self.forward_prob and not self._forward_blocked():
                self._log("[BWv2] action=forward in room")
                return a.move_forward
            # commit to a discrete turn and then go straight to the wall
            turn_sign = +1 if float(self.rng.random()) < 0.5 else -1
            curr_dir = float(agent.dir)
            self.target_dir = self._wrap(curr_dir + turn_sign * self.turn_step_rad)
            self.phase = "go_to_wall_align"
            self._log("[BWv2] action=NOOP enter go_to_wall_align")
            return a.do_nothing

        if self.phase == "go_to_wall_align":
            turn = self._turn_toward(self.target_dir)
            if turn is not None:
                self._log(f"[BWv2] action=turn ({'L' if turn==a.turn_left else 'R'}) in go_to_wall_align")
                return turn
            self.phase = "go_to_wall_move"
            self._log("[BWv2] action=NOOP enter go_to_wall_move")
            return a.do_nothing

        if self.phase == "go_to_wall_move":
            if not self._forward_blocked():
                self._log("[BWv2] action=forward to wall")
                return a.move_forward
            # Hit wall: turn around, then go to look phase
            self.target_dir = self._wrap(float(agent.dir) + math.pi)
            self.phase = "turn_around_align"
            self._log("[BWv2] action=NOOP enter turn_around_align")
            return a.do_nothing

        if self.phase == "turn_around_align":
            turn = self._turn_toward(self.target_dir)
            if turn is not None:
                self._log(f"[BWv2] action=turn ({'L' if turn==a.turn_left else 'R'}) in turn_around_align")
                return turn
            self.phase = "look_align"
            self.look_remaining = self.observe_steps
            self._log("[BWv2] action=NOOP enter look_align")
            return a.do_nothing

        # fallback
        return a.do_nothing

def _wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _wrap_angle_0_2pi(a: float) -> float:
    """Wrap an angle in radians to [0, 2π)."""
    two_pi = 2.0 * math.pi
    return float(a % two_pi)


def _agent_frame_components(agent_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 2D forward/right unit vectors in the XZ plane for each agent_dir (radians).

    MiniWorld convention:
      dir_vec = (cos(dir), 0, -sin(dir))  => forward2 = (cos, -sin) in (x,z)
      right_vec = (sin(dir), 0, cos(dir)) => right2  = (sin, cos)  in (x,z)
    """
    c = np.cos(agent_dir)
    s = np.sin(agent_dir)
    forward2 = np.stack([c, -s], axis=-1)  # (...,2)
    right2 = np.stack([s, c], axis=-1)     # (...,2)
    return forward2, right2


def _to_agent_frame(delta_xz: np.ndarray, agent_dir: np.ndarray) -> np.ndarray:
    """
    Convert world XZ deltas into the agent-normalized frame where the agent is at (0,0)
    and facing +X ("east").

    Returns rel_xz (...,2) where:
      rel_x = "in front of the agent"
      rel_z = "to the agent's right"
    """
    forward2, right2 = _agent_frame_components(agent_dir)
    rel_x = np.sum(delta_xz * forward2, axis=-1, keepdims=True)
    rel_z = np.sum(delta_xz * right2, axis=-1, keepdims=True)
    return np.concatenate([rel_x, rel_z], axis=-1)


CORNER_CAMERA_NAMES = (
    "xmin_zmin",
    "xmax_zmin",
    "xmin_zmax",
    "xmax_zmax",
)


def _render_corner_cameras(
    env: gym.Env,
    camera_height: float,
    camera_inset: float,
    camera_fov_y: float,
) -> np.ndarray:
    """Render four elevated corner cameras, all aimed at the room center."""

    world = env.unwrapped
    inset = max(0.0, float(camera_inset))
    x0 = float(world.min_x) + inset
    x1 = float(world.max_x) - inset
    z0 = float(world.min_z) + inset
    z1 = float(world.max_z) - inset
    if x0 >= x1 or z0 >= z1:
        raise ValueError("corner camera inset is too large for this map")

    target = np.array(
        [
            (float(world.min_x) + float(world.max_x)) * 0.5,
            0.75,
            (float(world.min_z) + float(world.max_z)) * 0.5,
        ],
        dtype=float,
    )
    eyes = (
        np.array([x0, camera_height, z0], dtype=float),
        np.array([x1, camera_height, z0], dtype=float),
        np.array([x0, camera_height, z1], dtype=float),
        np.array([x1, camera_height, z1], dtype=float),
    )
    return np.stack(
        [
            world.render_camera(
                eye,
                target,
                frame_buffer=world.vis_fb,
                fov_y=camera_fov_y,
                render_agent=True,
            )
            for eye in eyes
        ],
        axis=0,
    )


def run_rollout(
    env: gym.Env,
    steps: int,
    align_heading_zero: bool,
    segment_len: int,
    policy_name: str,
    policy_kwargs: dict,
    seed: Optional[int] = None,
    observe_steps: int = 5,
    capture_top: bool = False,
    capture_top_sequence: bool = True,
    capture_rgb: bool = True,
    capture_depth: bool = True,
    store_block_info: bool = False,
    capture_corner_cameras: bool = False,
    corner_camera_height: float = 8.0,
    corner_camera_inset: float = 1.0,
    corner_camera_fov_y: float = 60.0,
) -> Tuple[
    Optional[np.ndarray],  # rgb
    Optional[np.ndarray],  # depth
    np.ndarray,  # actions
    Optional[np.ndarray],  # top or None
    np.ndarray,  # agent_pos (T+1,3)
    np.ndarray,  # delta_xz (T,2)
    np.ndarray,  # delta_dir (T,)
    np.ndarray,  # agent_dir (T,)
    Optional[dict],  # top_view_scale (or None)
    Optional[dict],  # block_info (or None)
    Optional[np.ndarray],  # corner camera frames (T,4,H,W,3), or None
    Optional[np.ndarray],  # agent camera frames (T,N,H,W,3), or None
    Optional[dict],  # multi-agent trajectories, or None
]:
    obs_list = []
    depth_list = []
    top_list = [] if capture_top else None
    top_view_scale: Optional[dict] = None
    actions = []
    agent_pos_list = []
    agent_dir_list = []
    # Block info capture (full trajectory length T+1, trimmed to T on return)
    block_pos_list = []
    corner_camera_list = [] if capture_corner_cameras else None
    world = env.unwrapped
    is_multi_agent = len(world.agents) > 1
    agent_camera_list = [] if is_multi_agent else None
    all_agent_pos_list = [] if is_multi_agent else None
    all_agent_dir_list = [] if is_multi_agent else None

    obs, _ = env.reset(seed=seed)
    if align_heading_zero:
        for agent in world.agents:
            agent.dir = 0.0
    for agent in world.agents:
        agent.dir = _wrap_angle_0_2pi(agent.dir)

    def make_policy():
        if policy_name == "back_and_forth":
            return BackAndForthPolicy(segment_len=segment_len)
        if policy_name == "center_rotate":
            return CenterRotatePolicy(env=env)
        if policy_name == "do_nothing":
            return DoNothingPolicy(env=env)
        if policy_name == "edge_plus":
            return EdgePlusPolicy(env=env, observe_steps=observe_steps)
        if policy_name == "biased_walk_v2":
            return BiasedWalkV2Policy(
                env=env,
                forward_prob=policy_kwargs.get("forward_prob", 0.8),
                observe_steps=observe_steps,
                debug=policy_kwargs.get("debug", False),
            )
        if policy_name == "peekaboo_motion":
            return PeekabooMotionPolicy(
                env=env,
                observe_inward_steps=policy_kwargs.get("observe_inward_steps", observe_steps),
                observe_outward_steps=policy_kwargs.get("observe_outward_steps", max(1, observe_steps * 4)),
            )
        if policy_name == "peeakboo":
            return PeeakbooPolicy(env=env, observe_steps=observe_steps)
        if policy_name == "blockmover":
            return BlockMoverPolicy(env=env)
        return BiasedRandomPolicy(
            env=env,
            forward_prob=policy_kwargs.get("forward_prob", 0.8),
            turn_left_weight=policy_kwargs.get("turn_left_weight", 1.0),
            turn_right_weight=policy_kwargs.get("turn_right_weight", 1.0),
            wall_buffer=policy_kwargs.get("wall_buffer", 1.5),
            avoid_turning_into_walls=policy_kwargs.get(
                "avoid_turning_into_walls", True
            ),
            lookahead_mult=policy_kwargs.get("lookahead_mult", 2.0),
        )

    # Policies access env.agent for backward compatibility. Bind each policy to
    # its own agent while constructing it and whenever it chooses an action.
    policies = []
    primary_agent = world.agent
    for agent in world.agents:
        world.agent = agent
        policies.append(make_policy())
    world.agent = primary_agent

    # Policy may have adjusted spawn pose; ensure heading in [0, 2π) before first capture
    for agent in world.agents:
        agent.dir = _wrap_angle_0_2pi(agent.dir)
    # Collect the primary render/depth only when requested. Camera-only dataset
    # generation avoids retaining these large, unused frame buffers.
    if capture_rgb:
        obs_list.append(env.render())
    if capture_depth:
        depth_list.append(env.unwrapped.render_depth(env.unwrapped.vis_fb))
    # Initial agent state
    agent_pos_list.append(env.unwrapped.agent.pos.copy())
    agent_dir_list.append(_wrap_angle_0_2pi(env.unwrapped.agent.dir))
    if is_multi_agent:
        # Per-agent streams use the observation buffer resolution. The visual
        # buffer remains available at its independent size for maps and CCTV.
        agent_camera_list.append(world.render_agent_views(world.obs_fb))
        all_agent_pos_list.append(np.stack([a.pos.copy() for a in world.agents]))
        all_agent_dir_list.append(
            np.array([_wrap_angle_0_2pi(a.dir) for a in world.agents], dtype=np.float32)
        )

    # Blocks: define a stable ordering within the episode
    block_info_static = None
    blocks = None
    if store_block_info:
        try:
            blocks = [e for e in env.unwrapped.entities if isinstance(e, Box)]
        except Exception:
            blocks = []
        block_info_static = {
            "block_ids": list(range(len(blocks))),
            "block_colors": [getattr(b, "color", None) for b in blocks],
            "block_textures": [getattr(b, "tex_name", None) for b in blocks],
        }
        if len(blocks) == 0:
            block_pos_list.append(np.zeros((0, 3), dtype=np.float32))
        else:
            block_pos_list.append(np.stack([b.pos.copy() for b in blocks], axis=0).astype(np.float32))

    if capture_top:
        # Capture scale once on the first call
        top, scale = env.unwrapped.render_top_view(
            env.unwrapped.vis_fb, render_agent=True, return_scale=True
        )
        top_list.append(top)
        top_view_scale = {
            "x_scale": float(scale["x_scale"]),
            "z_scale": float(scale["z_scale"]),
            "x_offset": float(scale["x_offset"]),
            "z_offset": float(scale["z_offset"]),
        }
    if capture_corner_cameras:
        corner_camera_list.append(
            _render_corner_cameras(
                env,
                corner_camera_height,
                corner_camera_inset,
                corner_camera_fov_y,
            )
        )
    for t in range(steps):
        chosen_actions = []
        for agent, policy in zip(world.agents, policies):
            world.agent = agent
            chosen_actions.append(policy.action(t))
        world.agent = primary_agent
        a = chosen_actions[0] if not is_multi_agent else np.asarray(chosen_actions, dtype=np.int64)
        obs, reward, term, trunc, info = env.step(a)
        # MiniWorld accumulates heading; normalize to [0, 2π) for consistency
        for agent in world.agents:
            agent.dir = _wrap_angle_0_2pi(agent.dir)
        if capture_rgb:
            obs_list.append(env.render())
        if capture_depth:
            depth_list.append(env.unwrapped.render_depth(env.unwrapped.vis_fb))
        if capture_top and capture_top_sequence:
            top = env.unwrapped.render_top_view(env.unwrapped.vis_fb, render_agent=True)
            top_list.append(top)
        if capture_corner_cameras:
            corner_camera_list.append(
                _render_corner_cameras(
                    env,
                    corner_camera_height,
                    corner_camera_inset,
                    corner_camera_fov_y,
                )
            )
        actions.append(a)
        # Record agent state after step
        agent_pos_list.append(env.unwrapped.agent.pos.copy())
        agent_dir_list.append(_wrap_angle_0_2pi(env.unwrapped.agent.dir))
        if is_multi_agent:
            agent_camera_list.append(world.render_agent_views(world.obs_fb))
            all_agent_pos_list.append(np.stack([a.pos.copy() for a in world.agents]))
            all_agent_dir_list.append(
                np.array([_wrap_angle_0_2pi(a.dir) for a in world.agents], dtype=np.float32)
            )
        if store_block_info:
            if blocks is None:
                blocks = [e for e in env.unwrapped.entities if isinstance(e, Box)]
            if len(blocks) == 0:
                block_pos_list.append(np.zeros((0, 3), dtype=np.float32))
            else:
                block_pos_list.append(np.stack([b.pos.copy() for b in blocks], axis=0).astype(np.float32))

        if term or trunc:
            break

    # Keep exactly one frame per executed transition (drop the extra terminal frame)
    steps_executed = len(actions)
    rgb_arr = (
        np.stack(obs_list[:steps_executed], axis=0) if (capture_rgb and obs_list) else None
    )
    depth_arr = (
        np.stack(depth_list[:steps_executed], axis=0)
        if (capture_depth and depth_list)
        else None
    )
    actions_arr = np.array(actions, dtype=np.int64)  # (T,)
    top_arr = (
        np.stack(top_list[:steps_executed], axis=0) if (capture_top and top_list) else None
    )
    corner_camera_arr = (
        np.stack(corner_camera_list[:steps_executed], axis=0)
        if (capture_corner_cameras and corner_camera_list)
        else None
    )
    agent_camera_arr = (
        np.stack(agent_camera_list[:steps_executed], axis=0)
        if (is_multi_agent and agent_camera_list)
        else None
    )

    # Agent trajectories
    # Compute deltas from full trajectory (length T+1)
    agent_pos_full = np.stack(agent_pos_list, axis=0)
    agent_dir_full = np.array(agent_dir_list, dtype=np.float32)
    delta_xz = agent_pos_full[1: steps_executed + 1, (0, 2)] - agent_pos_full[
        :steps_executed, (0, 2)
    ]  # (T,2)
    delta_dir = _wrap_angle(
        agent_dir_full[1: steps_executed + 1] - agent_dir_full[:steps_executed]
    )  # (T,)
    # Trim absolute positions to match kept frames
    agent_pos = agent_pos_full[:steps_executed]  # (T,3)

    # Absolute heading per kept frame (length T)
    agent_dir = agent_dir_full[:steps_executed]

    block_info = None
    if store_block_info:
        # Full length is T+1; we convert into per-kept-frame (T) values
        if len(block_pos_list) != (steps_executed + 1):
            # Best-effort: align by truncation/padding
            block_pos_list = block_pos_list[: steps_executed + 1]
            while len(block_pos_list) < (steps_executed + 1):
                block_pos_list.append(block_pos_list[-1].copy() if block_pos_list else np.zeros((0, 3), dtype=np.float32))

        block_pos_full = np.stack(block_pos_list, axis=0).astype(np.float32)  # (T+1,N,3)
        block_pos = block_pos_full[:steps_executed]  # (T,N,3) aligned to kept frames
        block_vel_world = (block_pos_full[1: steps_executed + 1] - block_pos_full[:steps_executed]).astype(np.float32)  # (T,N,3)

        # Agent vel in world coords aligned to kept frames (T,3)
        agent_vel_world = (agent_pos_full[1: steps_executed + 1] - agent_pos_full[:steps_executed]).astype(np.float32)

        # Relative positions: subtract agent position and rotate into agent frame (XZ only)
        block_delta_xz = block_pos[:, :, (0, 2)] - agent_pos[:, (0, 2)][:, None, :]
        block_rel_xz = _to_agent_frame(block_delta_xz, agent_dir[:, None])  # (T,N,2)

        # Relative velocities: subtract agent velocity, then rotate into agent frame (XZ only)
        rel_vel_xz_world = block_vel_world[:, :, (0, 2)] - agent_vel_world[:, (0, 2)][:, None, :]
        block_rel_vel_xz = _to_agent_frame(rel_vel_xz_world, agent_dir[:, None])  # (T,N,2)

        block_info = {
            **(block_info_static or {}),
            "block_pos_world": torch.from_numpy(block_pos),             # (T,N,3)
            "block_vel_world": torch.from_numpy(block_vel_world),       # (T,N,3)
            "block_pos_agent": torch.from_numpy(block_rel_xz.astype(np.float32)),      # (T,N,2)
            "block_vel_agent": torch.from_numpy(block_rel_vel_xz.astype(np.float32)),  # (T,N,2)
            "agent_pos_world": torch.from_numpy(agent_pos.astype(np.float32)),         # (T,3)
            "agent_dir": torch.from_numpy(agent_dir.astype(np.float32)),               # (T,)
        }

    multi_agent_info = None
    if is_multi_agent:
        all_pos_full = np.stack(all_agent_pos_list, axis=0).astype(np.float32)
        all_dir_full = np.stack(all_agent_dir_list, axis=0).astype(np.float32)
        multi_agent_info = {
            "agent_pos": all_pos_full[:steps_executed],
            "agent_dir": all_dir_full[:steps_executed],
            "delta_xz": (
                all_pos_full[1 : steps_executed + 1, :, (0, 2)]
                - all_pos_full[:steps_executed, :, (0, 2)]
            ).astype(np.float32),
            "delta_dir": _wrap_angle(
                all_dir_full[1 : steps_executed + 1]
                - all_dir_full[:steps_executed]
            ).astype(np.float32),
        }

    return rgb_arr, depth_arr, actions_arr, top_arr, agent_pos, delta_xz, delta_dir, agent_dir, top_view_scale, block_info, corner_camera_arr, agent_camera_arr, multi_agent_info


def write_mp4_rgb(out_path: str, frames: np.ndarray, fps: int = 15):
    import imageio

    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    # Use the FFmpeg writer; "quality" is not a valid ffmpeg arg. Use bitrate/CRF instead.
    with imageio.get_writer(
        out_path,
        fps=fps,
        codec="libx264",
        format="FFMPEG",
        pixelformat="yuv420p",
        bitrate="8M",
    ) as writer:
        for frame in frames:
            writer.append_data(frame)


def write_rgb_frame(out_path: str, frame: np.ndarray):
    """Write one RGB frame without wrapping it in a video container."""
    import imageio.v2 as imageio

    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    imageio.imwrite(out_path, frame)


def write_corner_camera_videos(
    out_prefix: str, frames: np.ndarray, include_montage: bool = True
):
    """Save four camera streams and, optionally, a 2x2 synchronized montage."""

    for camera_idx, camera_name in enumerate(CORNER_CAMERA_NAMES):
        write_mp4_rgb(
            f"{out_prefix}_corner_{camera_name}.mp4",
            frames[:, camera_idx],
        )

    if include_montage:
        top_row = np.concatenate([frames[:, 0], frames[:, 1]], axis=2)
        bottom_row = np.concatenate([frames[:, 2], frames[:, 3]], axis=2)
        montage = np.concatenate([top_row, bottom_row], axis=1)
        write_mp4_rgb(f"{out_prefix}_corners_2x2.mp4", montage)


def write_agent_camera_videos(
    out_prefix: str, frames: np.ndarray, include_montage: bool = True
):
    """Save each first-person stream and, optionally, their synchronized grid."""

    for agent_idx in range(frames.shape[1]):
        write_mp4_rgb(f"{out_prefix}_agent_{agent_idx}_rgb.mp4", frames[:, agent_idx])
    if include_montage:
        montage = np.stack(
            [MiniWorldEnv.tile_agent_views(step_views) for step_views in frames], axis=0
        )
        write_mp4_rgb(f"{out_prefix}_agents_grid.mp4", montage)


def _generate_one(idx: int, ns: SimpleNamespace):
    # Construct per-item args namespace for env
    args = ns.args
    # Derive block directory and filenames
    block_id = idx // ns.block_size
    item_id = idx % ns.block_size
    block_dir = Path(ns.dataset_root) / f"{block_id}"
    block_dir.mkdir(parents=True, exist_ok=True)
    stem = str(item_id).zfill(ns.file_digits)
    out_prefix = str(block_dir / stem)

    # Seed per item for reproducibility
    # Choose a per-item seed
    if args.seed is None:
        # High-entropy seed using OS randomness
        import secrets

        item_seed = secrets.randbits(64)
    else:
        item_seed = int(args.seed) + idx

    # Build env with same knobs
    env_args = SimpleNamespace(**vars(args))
    env_args.out_prefix = out_prefix
    env_args.no_time_limit = True  # in dataset mode, default to ignore time limit

    # Make sure domain randomization can vary per item while still reproducible
    env = build_env(env_args)

    # Apply seed via gym API
    env.reset(seed=item_seed)

    policy_kwargs = dict(
        forward_prob=args.forward_prob,
        turn_left_weight=args.turn_left_weight,
        turn_right_weight=args.turn_right_weight,
        wall_buffer=args.wall_buffer,
        avoid_turning_into_walls=args.avoid_turning_into_walls,
        lookahead_mult=args.lookahead_mult,
        debug=args.debug_join,
        observe_inward_steps=(args.observe_inward_steps if args.observe_inward_steps is not None else args.observe_steps),
        observe_outward_steps=(args.observe_outward_steps if args.observe_outward_steps is not None else (4 * args.observe_steps)),
    )

    rgb, depth, actions, top, agent_pos, delta_xz, delta_dir, agent_dir, top_view_scale, block_info, corner_cameras, agent_cameras, multi_agent_info = run_rollout(
        env,
        args.steps,
        align_heading_zero=args.heading_zero,
        segment_len=args.segment_len,
        policy_name=args.policy,
        policy_kwargs=policy_kwargs,
        seed=item_seed,
        observe_steps=args.observe_steps,
        capture_top=(args.debug_join or args.output_2d_map or args.output_2d_map_frame),
        capture_top_sequence=(args.debug_join or args.output_2d_map),
        capture_rgb=(not args.camera_streams_only or args.debug_join),
        capture_depth=not args.camera_streams_only,
        store_block_info=getattr(args, "store_block_info", False),
        capture_corner_cameras=getattr(args, "four_corner_cameras", False),
        corner_camera_height=args.corner_camera_height,
        corner_camera_inset=args.corner_camera_inset,
        corner_camera_fov_y=args.corner_camera_fov_y,
    )

    if not args.camera_streams_only:
        assert rgb is not None and depth is not None
        write_mp4_rgb(f"{out_prefix}_rgb.mp4", rgb)
        # Save raw depth (float32) without quantization
        torch.save(torch.from_numpy(depth).to(torch.float32), f"{out_prefix}_depth.pt")

    # Relation labeling consumes this file even in compact camera-only datasets.
    meta = {
        "actions": torch.tensor(actions, dtype=torch.long),
        "agent_pos": torch.tensor(agent_pos, dtype=torch.float32),
        "delta_xz": torch.tensor(delta_xz, dtype=torch.float32),
        "delta_dir": torch.tensor(delta_dir, dtype=torch.float32),
        "agent_dir": torch.tensor(agent_dir, dtype=torch.float32),
    }
    if multi_agent_info is not None:
        meta.update(
            {
                "multi_agent_pos": torch.from_numpy(multi_agent_info["agent_pos"]),
                "multi_agent_dir": torch.from_numpy(multi_agent_info["agent_dir"]),
                "multi_agent_delta_xz": torch.from_numpy(multi_agent_info["delta_xz"]),
                "multi_agent_delta_dir": torch.from_numpy(multi_agent_info["delta_dir"]),
            }
        )
    if (args.output_2d_map or args.output_2d_map_frame) and top_view_scale is not None:
        meta["top_view_scale"] = {k: float(v) for k, v in top_view_scale.items()}
    torch.save(meta, f"{out_prefix}_actions.pt")
    if args.debug_join and top is not None:
        assert rgb is not None
        H, W = rgb.shape[1], rgb.shape[2]
        if top.shape[1] != H or top.shape[2] != W:
            import cv2

            resized = [cv2.resize(f, (W, H), interpolation=cv2.INTER_NEAREST) for f in top]
            top = np.stack(resized, axis=0)
        side_by_side = np.concatenate([rgb, top], axis=2)
        write_mp4_rgb(f"{out_prefix}_debug.mp4", side_by_side)

    if args.output_2d_map and top is not None:
        write_mp4_rgb(f"{out_prefix}_map_2d.mp4", top)
    if args.output_2d_map_frame and top is not None:
        write_rgb_frame(f"{out_prefix}_map_2d.png", top[0])

    if getattr(args, "store_block_info", False) and block_info is not None:
        torch.save(block_info, f"{out_prefix}_block_info.pt")
    if corner_cameras is not None:
        write_corner_camera_videos(
            out_prefix, corner_cameras, include_montage=not args.camera_streams_only
        )
    if agent_cameras is not None:
        write_agent_camera_videos(
            out_prefix, agent_cameras, include_montage=not args.camera_streams_only
        )

    env.close()
    return idx


def run_parallel_dataset(args):
    # DEPRECATED: in-process parallel dataset generation. Use scripts.generate_videos_batch instead.
    # Leaving this stub to avoid breaking callers; consider removing in future.
    raise RuntimeError(
        "Deprecated: Use 'python -m scripts.generate_videos_batch -- ...' to run multi-generation via subprocesses."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-name", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--out-prefix", type=str, required=False)
    # Render (RGB) resolution
    parser.add_argument("--render-width", type=int, default=128)
    parser.add_argument("--render-height", type=int, default=128)
    # Observation/depth buffer resolution (used by depth unless overridden)
    parser.add_argument("--obs-width", type=int, default=128)
    parser.add_argument("--obs-height", type=int, default=128)
    parser.add_argument("--top_view", action="store_true")
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--no-time-limit", action="store_true")
    parser.add_argument("--heading-zero", action="store_true")
    parser.add_argument("--segment-len", type=int, default=10, help="steps to move forward before turning around")

    # Movement/env customization flags (mirror manual_control)
    parser.add_argument("--turn-step-deg", type=float, default=None)
    parser.add_argument("--forward-step", type=float, default=None)
    parser.add_argument("--box-speed-scale", type=float, default=None)
    parser.add_argument("--box-allow-overlap", action="store_true")
    parser.add_argument("--agent-box-allow-overlap", action="store_true")
    parser.add_argument("--box-random-orientation", action="store_true")
    parser.add_argument("--blocks-static", action="store_true", help="do not move boxes; keep them static")
    parser.add_argument("--block-torus-wrap", action="store_true", help="blocks wrap across walls (torus); agent unchanged")
    parser.add_argument("--grid-mode", action="store_true")
    parser.add_argument("--grid-vel-min", type=int, default=-1)
    parser.add_argument("--grid-vel-max", type=int, default=1)
    parser.add_argument("--grid-cardinal-only", action="store_true", help="grid mode: restrict block motion to cardinal directions only")
    # Block count and color palette controls (MovingBlockWorld)
    parser.add_argument("--num-blocks", type=int, default=None, help="override number of blocks")
    parser.add_argument("--num-blocks-min", type=int, default=None, help="min number of blocks (sampled uniformly if max is set)")
    parser.add_argument("--num-blocks-max", type=int, default=None, help="max number of blocks (sampled uniformly if min is set)")
    parser.add_argument("--ensure-base-palette", action="store_true", help="ensure at least one of each base colors: green, red, yellow, blue, purple, gray; remainder random")
    parser.add_argument("--debug-join", dest="debug_join", action="store_true", help="save a side-by-side debug video with RGB (left) and top-view map (right)")
    parser.add_argument("--output-2d-map", dest="output_2d_map", action="store_true", help="save the top-view map as a separate MP4 named *_map_2d.mp4")
    parser.add_argument(
        "--output-2d-map-frame",
        action="store_true",
        help="save only the initial top-view map frame as *_map_2d.png",
    )
    parser.add_argument(
        "--camera-streams-only",
        action="store_true",
        help=(
            "save individual agent/CCTV streams, action metadata, and requested map "
            "outputs; skip primary RGB, depth, and camera montage files"
        ),
    )
    parser.add_argument(
        "--store-block-info",
        dest="store_block_info",
        action="store_true",
        help="save per-timestep block metadata to <out-prefix>_block_info.pt (positions/velocities in world + agent-normalized frame, plus agent pose)",
    )
    parser.add_argument("--spawn-wall-buffer", type=float, default=1.0, help="extra buffer from walls when spawning agent and boxes (meters)")
    parser.add_argument("--room-size", type=int, default=12, help="square room side length in meters (e.g., 12)")
    parser.add_argument("--cam-fov-y", type=float, default=None, help="camera vertical field of view in degrees (locks to this value if provided)")
    parser.add_argument("--even-lighting", action="store_true", help="use uniform ambient lighting (no directional shading)")
    parser.add_argument("--floor-tex", type=str, default="concrete", help="floor texture name (see miniworld/textures), default white")
    # parser.add_argument("--floor-tex", type=str, default="ceiling_tile_noborder", help="floor texture name (see miniworld/textures), default white")
    parser.add_argument("--wall-tex", type=str, default="white", help="wall texture name, default white")
    parser.add_argument("--ceil-tex", type=str, default="ceiling_tile_noborder", help="ceiling texture name, default white")
    parser.add_argument("--box-tex", type=str, default=None, help="box texture name (e.g., 'airduct_grate'); default none for solid color")
    parser.add_argument("--randomize-box-tex", action="store_true", help="assign a random texture per box from a default pool")
    parser.add_argument("--randomize-wall-tex", action="store_true", help="randomize wall texture from default pool ['brick_wall','drywall','wood']")
    parser.add_argument("--randomize-floor-tex", action="store_true", help="randomize floor texture from default pool ['cardboard','grass','concrete']")
    parser.add_argument("--box-and-ball", action="store_true", help="randomly spawn boxes or tall textured balls (height follows block-height)")
    # parser.add_argument("--ceil-tex", type=str, default="wood", help="ceiling texture name, default white")
    # Block size controls (MovingBlockWorld): uniform footprint and/or height
    parser.add_argument("--block-size-xy", type=float, default=None, help="if set, use this x/z size (meters) for all blocks")
    parser.add_argument("--block-height", type=float, default=None, help="if set, use this height (meters) for all blocks")
    parser.add_argument("--num-static-objects", type=int, default=0, help="place this many well-spaced static mesh objects; the first is centered")
    parser.add_argument("--static-object-meshes", type=str, default="office_desk,office_chair,barrel,cone,tree_pine", help="comma-separated mesh names used for static scenery")
    parser.add_argument("--static-object-spacing", type=float, default=3.0, help="grid spacing between static scenery objects in meters")
    parser.add_argument("--four-corner-cameras", action="store_true", help="save four elevated fixed-camera videos plus a 2x2 montage")
    parser.add_argument("--corner-camera-height", type=float, default=8.0, help="fixed corner camera height in meters")
    parser.add_argument("--corner-camera-inset", type=float, default=1.0, help="camera inset from each room corner in meters")
    parser.add_argument("--corner-camera-fov-y", type=float, default=60.0, help="vertical field of view for fixed corner cameras")

    # Parallel dataset generation (DEPRECATED): use scripts.generate_videos_batch
    parser.add_argument("--dataset-root", type=str, default=None, help="DEPRECATED: use scripts.generate_videos_batch for multi-generation")
    parser.add_argument("--num-videos", type=int, default=0, help="DEPRECATED")
    parser.add_argument("--block-size", type=int, default=100, help="DEPRECATED")
    parser.add_argument("--num-processes", type=int, default=4, help="DEPRECATED")
    parser.add_argument("--file-digits", type=int, default=4, help="DEPRECATED")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="base seed for deterministic generation across items; if omitted, each item uses a random seed",
    )

    # Policy selection and knobs
    parser.add_argument("--policy", type=str, default="biased_random", choices=["biased_random", "biased_walk_v2", "back_and_forth", "center_rotate", "do_nothing", "edge_plus", "peeakboo", "peekaboo_motion", "blockmover"], help="which control policy to use")
    parser.add_argument("--forward-prob", type=float, default=0.8, help="biased_random: probability of moving forward when safe")
    parser.add_argument("--turn-left-weight", type=float, default=1.0, help="biased_random: relative weight for choosing left turns")
    parser.add_argument("--turn-right-weight", type=float, default=1.0, help="biased_random: relative weight for choosing right turns")
    parser.add_argument("--wall-buffer", type=float, default=1.5, help="biased_random: minimum distance from walls before turning away")
    parser.add_argument("--avoid-turning-into-walls", action="store_true", help="biased_random: when turning, prefer direction that increases distance to walls")
    parser.add_argument("--lookahead-mult", type=float, default=2.0, help="biased_random: lookahead distance multiplier relative to max forward step")
    # Agent spawn option: place agent at the center (uses env support)
    parser.add_argument("--agent-center-start", action="store_true", help="spawn the agent at the room center (top-left of middle for even sizes)")
    parser.add_argument("--num-agents", type=int, choices=range(1, 5), default=1, metavar="{1,2,3,4}", help="number of independently controlled agents; 3 or 4 produces a multi-camera grid")
    parser.add_argument("--agent-mesh", type=str, default=None, help="optional mesh name used to render agent bodies (for example: agent_robot)")
    # EdgePlus/Peekaboo observation duration
    parser.add_argument("--observe-steps", type=int, default=5, help="edge_plus: number of NOOP steps to observe at each edge center; also used as default inward observe for peekaboo_motion")
    parser.add_argument("--observe-inward-steps", type=int, default=None, help="peekaboo_motion: number of NOOP steps to observe inward at edge (defaults to --observe-steps)")
    parser.add_argument("--observe-outward-steps", type=int, default=None, help="peekaboo_motion: number of NOOP steps to observe outward at edge (defaults to 4x inward)")

    args = parser.parse_args()

    # For multi-agent rollouts, treat --out-prefix as an output directory. This
    # keeps all synchronized camera streams and metadata together instead of
    # scattering files such as out/multi_agent_0_rgb.mp4 across out/.
    if args.num_agents > 1:
        output_dir = Path(args.out_prefix or "./out/multi")
        output_dir.mkdir(parents=True, exist_ok=True)
        args.out_prefix = str(output_dir / "multi")
    elif not args.out_prefix:
        parser.error("--out-prefix is required for single-agent generation")

    # If dataset_root is provided, run parallel generation
    if args.dataset_root:
        run_parallel_dataset(args)
        return

    env = build_env(args)
    print(f"Miniworld v{miniworld.__version__}, Env: {args.env_name}")

    policy_kwargs = dict(
        forward_prob=args.forward_prob,
        turn_left_weight=args.turn_left_weight,
        turn_right_weight=args.turn_right_weight,
        wall_buffer=args.wall_buffer,
        avoid_turning_into_walls=args.avoid_turning_into_walls,
        lookahead_mult=args.lookahead_mult,
        debug=args.debug_join,
        observe_inward_steps=(args.observe_inward_steps if getattr(args, "observe_inward_steps", None) is not None else args.observe_steps),
        observe_outward_steps=(args.observe_outward_steps if getattr(args, "observe_outward_steps", None) is not None else (4 * args.observe_steps)),
    )

    rgb, depth, actions, top, agent_pos, delta_xz, delta_dir, agent_dir, top_view_scale, block_info, corner_cameras, agent_cameras, multi_agent_info = run_rollout(
        env,
        args.steps,
        align_heading_zero=args.heading_zero,
        segment_len=args.segment_len,
        policy_name=args.policy,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        observe_steps=args.observe_steps,
        capture_top=(args.debug_join or args.output_2d_map or args.output_2d_map_frame),
        capture_top_sequence=(args.debug_join or args.output_2d_map),
        capture_rgb=(not args.camera_streams_only or args.debug_join),
        capture_depth=not args.camera_streams_only,
        store_block_info=getattr(args, "store_block_info", False),
        capture_corner_cameras=args.four_corner_cameras,
        corner_camera_height=args.corner_camera_height,
        corner_camera_inset=args.corner_camera_inset,
        corner_camera_fov_y=args.corner_camera_fov_y,
    )

    # Skip the large primary RGB/depth outputs in compact camera-only mode.
    if not args.camera_streams_only:
        assert rgb is not None and depth is not None
        write_mp4_rgb(f"{args.out_prefix}_rgb.mp4", rgb)
        # Save raw depth (float32) without quantization
        torch.save(torch.from_numpy(depth).to(torch.float32), f"{args.out_prefix}_depth.pt")

    # Relation labeling consumes this file even in compact camera-only datasets.
    meta = {
        "actions": torch.tensor(actions, dtype=torch.long),
        "agent_pos": torch.tensor(agent_pos, dtype=torch.float32),
        "delta_xz": torch.tensor(delta_xz, dtype=torch.float32),
        "delta_dir": torch.tensor(delta_dir, dtype=torch.float32),
        "agent_dir": torch.tensor(agent_dir, dtype=torch.float32),
    }
    if multi_agent_info is not None:
        meta.update(
            {
                "multi_agent_pos": torch.from_numpy(multi_agent_info["agent_pos"]),
                "multi_agent_dir": torch.from_numpy(multi_agent_info["agent_dir"]),
                "multi_agent_delta_xz": torch.from_numpy(multi_agent_info["delta_xz"]),
                "multi_agent_delta_dir": torch.from_numpy(multi_agent_info["delta_dir"]),
            }
        )
    if (args.output_2d_map or args.output_2d_map_frame) and top_view_scale is not None:
        # Save mapping to convert world (x,z) -> pixel (u,v)
        meta["top_view_scale"] = {
            k: float(v) for k, v in top_view_scale.items()
        }
    torch.save(meta, f"{args.out_prefix}_actions.pt")

    if args.debug_join and top is not None:
        assert rgb is not None
        # Concatenate RGB (left) and Top (right)
        # Ensure both are the same H,W
        H, W = rgb.shape[1], rgb.shape[2]
        if top.shape[1] != H or top.shape[2] != W:
            # Resize top to match RGB using simple nearest-neighbor
            import cv2

            resized = []
            for f in top:
                resized.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_NEAREST))
            top = np.stack(resized, axis=0)

        side_by_side = np.concatenate([rgb, top], axis=2)
        write_mp4_rgb(f"{args.out_prefix}_debug.mp4", side_by_side)

    if args.output_2d_map and top is not None:
        write_mp4_rgb(f"{args.out_prefix}_map_2d.mp4", top)
    if args.output_2d_map_frame and top is not None:
        write_rgb_frame(f"{args.out_prefix}_map_2d.png", top[0])

    if getattr(args, "store_block_info", False) and block_info is not None:
        torch.save(block_info, f"{args.out_prefix}_block_info.pt")
    if corner_cameras is not None:
        write_corner_camera_videos(
            args.out_prefix,
            corner_cameras,
            include_montage=not args.camera_streams_only,
        )
    if agent_cameras is not None:
        write_agent_camera_videos(
            args.out_prefix,
            agent_cameras,
            include_montage=not args.camera_streams_only,
        )

    print(f"Saved rollout files under: {Path(args.out_prefix).parent.resolve()}")

    env.close()


if __name__ == "__main__":
    main()
