"""Large open map seen by four CCTVs on one side; agents walk away from them.

There is no grid. Agents move with a continuous kinematic model
(`StochasticForwardWalker`): position and heading change by real-valued
amounts every frame. The env does not use the discrete MiniWorld actions.

Coordinate convention (MiniWorld):
    - The floor is the x-z plane, y is up.
    - An entity with heading `dir` faces the unit vector (cos dir, 0, -sin dir).
      So `dir = -pi/2` faces +z.

Layout:
    z = 0 wall      : the four CCTVs hang here and look toward +z.
    z = 0 .. clear  : no scenery, so nothing blocks the cameras near the wall.
    z = spawn       : agents start here (the generator picks the distance so
                      an agent fills about 1 % of a CCTV image).
    z -> length     : agents walk this way and grow smaller in the images.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from gymnasium import utils

from miniworld.entity import Ball, Box, COLOR_NAMES, MeshEnt
from miniworld.miniworld import MiniWorldEnv


# Real-world-like heights (metres) for the outdoor scenery meshes.
SCENERY_HEIGHTS = {
    "tree_pine": 4.0,
    "tree": 3.5,
    "barrel": 1.0,
    "cone": 0.7,
    "barrier": 1.0,
}


@dataclass(frozen=True)
class CctvPose:
    """One fixed pinhole camera.

    eye    : (3,) camera centre in world coordinates.
    target : (3,) point the optical axis goes through.
    fov_y  : vertical field of view in degrees.
    """

    eye: np.ndarray
    target: np.ndarray
    fov_y: float


class FarCctvWalk(MiniWorldEnv, utils.EzPickle):
    """Large rectangular map, static scenery, four one-sided CCTVs.

    Args:
        width            : map size along x (metres).
        length           : map size along z (metres). The cameras are at z = 0.
        num_scenery      : number of static meshes (trees, barrels, ...).
        scenery_meshes   : mesh names to sample scenery from.
        scenery_spacing  : minimum distance between two scenery centres.
        scenery_clear_z  : no scenery for z < this value (keeps camera views open).
        num_boxes        : number of static coloured boxes / balls (landmarks).
        camera_height    : CCTV height above the floor.
        camera_z         : CCTV distance from the z = 0 wall.
        camera_x_fracs   : CCTV x positions as fractions of `width`.
        camera_focus     : (x_frac, y, z) point that every CCTV looks at.
        camera_fov_y     : CCTV vertical field of view in degrees.
        camera_layout    : "one_sided" (z = 0 wall), "surround" (4 corners) or "random"
                           (a new random pose of every CCTV in every episode; see
                           `_sample_random_poses`).
        random_*         : the ranges of the "random" layout (metres).
        floor_tex_pool / wall_tex_pool : texture names sampled per episode.
    """

    def __init__(
        self,
        width: float = 40.0,
        length: float = 80.0,
        num_scenery: int = 36,
        scenery_meshes: Sequence[str] = ("tree_pine", "tree", "barrel", "cone", "barrier"),
        scenery_spacing: float = 4.0,
        scenery_clear_z: float = 8.0,
        num_boxes: int = 8,
        camera_height: float = 10.0,
        camera_z: float = 0.5,
        camera_x_fracs: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
        camera_focus: Sequence[float] = (0.5, 0.8, 20.0),
        camera_fov_y: float = 60.0,
        camera_layout: str = "one_sided",
        surround_z_range: Sequence[float] = (8.0, 72.0),
        surround_x_margin: float = 2.0,
        camera_clear_radius: float = 6.0,
        random_spawn_z: Sequence[float] = (10.0, 24.0),
        random_walk_ahead: float = 15.0,
        random_cam_dist: Sequence[float] = (12.0, 30.0),
        random_cam_height: Sequence[float] = (4.0, 14.0),
        random_target_jitter: Sequence[float] = (5.0, 8.0),
        random_cam_gap: float = 8.0,
        floor_tex_pool: Sequence[str] = ("grass", "concrete", "asphalt"),
        wall_tex_pool: Sequence[str] = ("brick_wall", "wood_planks", "cinder_blocks", "stucco"),
        **kwargs,
    ):
        self.width = float(width)
        self.length = float(length)
        self.num_scenery = int(num_scenery)
        self.scenery_meshes = list(scenery_meshes)
        self.scenery_spacing = float(scenery_spacing)
        self.scenery_clear_z = float(scenery_clear_z)
        self.num_boxes = int(num_boxes)
        self.camera_height = float(camera_height)
        self.camera_z = float(camera_z)
        self.camera_x_fracs = [float(f) for f in camera_x_fracs]
        self.camera_focus = [float(v) for v in camera_focus]
        self.camera_fov_y = float(camera_fov_y)
        self.camera_layout = str(camera_layout)
        self.surround_z_range = [float(v) for v in surround_z_range]
        self.surround_x_margin = float(surround_x_margin)
        self.camera_clear_radius = float(camera_clear_radius)
        self.random_spawn_z = [float(v) for v in random_spawn_z]
        self.random_walk_ahead = float(random_walk_ahead)
        self.random_cam_dist = [float(v) for v in random_cam_dist]
        self.random_cam_height = [float(v) for v in random_cam_height]
        self.random_target_jitter = [float(v) for v in random_target_jitter]
        self.random_cam_gap = float(random_cam_gap)
        self.random_poses: List[CctvPose] = []
        self.spawn_z: Optional[float] = None
        self.floor_tex_pool = list(floor_tex_pool)
        self.wall_tex_pool = list(wall_tex_pool)
        super().__init__(**kwargs)
        utils.EzPickle.__init__(
            self, width=width, length=length, num_scenery=num_scenery,
            scenery_meshes=scenery_meshes, scenery_spacing=scenery_spacing,
            scenery_clear_z=scenery_clear_z, num_boxes=num_boxes,
            camera_height=camera_height, camera_z=camera_z,
            camera_x_fracs=camera_x_fracs, camera_focus=camera_focus,
            camera_fov_y=camera_fov_y, camera_layout=camera_layout,
            surround_z_range=surround_z_range, surround_x_margin=surround_x_margin,
            camera_clear_radius=camera_clear_radius,
            random_spawn_z=random_spawn_z, random_walk_ahead=random_walk_ahead,
            random_cam_dist=random_cam_dist, random_cam_height=random_cam_height,
            random_target_jitter=random_target_jitter, random_cam_gap=random_cam_gap,
            floor_tex_pool=floor_tex_pool, wall_tex_pool=wall_tex_pool, **kwargs,
        )

    # ------------------------------------------------------------------ world
    def _gen_world(self):
        """Build the room, the static scenery and the landmark boxes."""

        # Open-sky room: no ceiling, so the elevated CCTVs see the sky.
        self.add_rect_room(
            min_x=0, max_x=self.width, min_z=0, max_z=self.length,
            floor_tex=str(self.np_random.choice(self.floor_tex_pool)),
            wall_tex=str(self.np_random.choice(self.wall_tex_pool)),
            no_ceiling=True,
        )
        self.scenery: List = []
        if self.camera_layout == "random":
            self._sample_random_poses()
        self._place_scenery()
        self._place_boxes()
        # MiniWorldEnv needs a placed primary agent; the generator moves every
        # agent to its spawn pose right after reset().
        self.place_agent(min_z=self.scenery_clear_z)

    def _free_position(self, radius: float, min_gap: float, min_z: float, tries: int = 400):
        """Sample an (x, 0, z) position that keeps `min_gap` from every entity.

        Returns None when no position is found within `tries` samples.
        """
        cam_xz = [p.eye[[0, 2]] for p in self.cctv_poses()] if self.camera_layout in ("surround", "random") else []
        for _ in range(tries):
            x = self.np_random.uniform(1.0 + radius, self.width - 1.0 - radius)
            z = self.np_random.uniform(max(min_z, 1.0 + radius), self.length - 1.0 - radius)
            pos = np.array([x, 0.0, z])
            if cam_xz and any(np.hypot(*(c - pos[[0, 2]])) < self.camera_clear_radius + radius for c in cam_xz):
                continue
            if all(np.hypot(*(e.pos - pos)[[0, 2]]) >= min_gap + e.radius + radius
                   for e in self.entities):
                return pos
        return None

    def _place_scenery(self):
        """Scatter static meshes over the map, never in the camera band."""
        for i in range(self.num_scenery):
            name = str(self.np_random.choice(self.scenery_meshes))
            ent = MeshEnt(mesh_name=name, height=SCENERY_HEIGHTS.get(name, 1.2), static=True)
            pos = self._free_position(ent.radius, self.scenery_spacing - 2 * ent.radius,
                                      self.scenery_clear_z)
            if pos is None:
                raise RuntimeError(f"placed only {i} of {self.num_scenery} scenery meshes")
            self.place_entity(ent, pos=pos, dir=float(self.np_random.uniform(-math.pi, math.pi)))
            self.scenery.append(ent)

    def _place_boxes(self):
        """Static coloured boxes and balls, used as landmarks in the images."""
        colors = list(self.np_random.choice(COLOR_NAMES, size=self.num_boxes, replace=True))
        for color in colors:
            if int(self.np_random.integers(0, 3)) == 0:
                ent = Ball(color=color, size=0.85)
            else:
                ent = Box(color=color, size=np.array([0.7, 0.7, 0.7]))
            pos = self._free_position(ent.radius, 1.5, self.scenery_clear_z)
            if pos is None:
                raise RuntimeError("no free position for a landmark box")
            self.place_entity(ent, pos=pos, dir=0.0)
            self.scenery.append(ent)

    # ---------------------------------------------------------------- cameras
    def _sample_random_poses(self):
        """New random poses of the four CCTVs for this episode ("random" layout).

        1. Spawn distance z0 ~ U(random_spawn_z). The agents start near (width / 2, z0) and walk
           toward +z, so the walk centre is c = (width / 2, 0, z0 + random_walk_ahead).
        2. Per CCTV: azimuth a ~ U(0, 2 pi) around c, ground distance d ~ U(random_cam_dist),
           height h ~ U(random_cam_height):  eye = (c_x + d cos a, h, c_z + d sin a).
           The eye must be 1 m inside the walls and at least random_cam_gap from the other eyes.
        3. Target = c + (U(-jx, jx), U(0.3, 1.0), U(-jz, jz)), jx, jz = random_target_jitter.
        Every pose uses camera_fov_y. Results: self.spawn_z, self.random_poses.
        """
        rng = self.np_random
        self.spawn_z = float(rng.uniform(*self.random_spawn_z))
        center = np.array([self.width / 2, 0.0, self.spawn_z + self.random_walk_ahead])
        jx, jz = self.random_target_jitter
        poses: List[CctvPose] = []
        for _ in range(4000):
            if len(poses) == 4:
                break
            # --- 2. eye on a random ring around the walk centre ---
            angle = rng.uniform(0.0, 2 * math.pi)
            dist = rng.uniform(*self.random_cam_dist)
            eye = np.array([center[0] + dist * math.cos(angle), rng.uniform(*self.random_cam_height),
                            center[2] + dist * math.sin(angle)])
            if not (1.0 <= eye[0] <= self.width - 1.0 and 1.0 <= eye[2] <= self.length - 1.0):
                continue
            if any(np.hypot(*(p.eye - eye)[[0, 2]]) < self.random_cam_gap for p in poses):
                continue
            # --- 3. target near the walk centre ---
            target = center + np.array([rng.uniform(-jx, jx), rng.uniform(0.3, 1.0), rng.uniform(-jz, jz)])
            poses.append(CctvPose(eye=eye, target=target, fov_y=self.camera_fov_y))
        if len(poses) < 4:
            raise RuntimeError("could not sample 4 random CCTV poses")
        self.random_poses = poses

    def cctv_poses(self) -> List[CctvPose]:
        """The four CCTVs: either one-sided along the z = 0 wall, or 4 corners surrounding the walk."""
        if self.camera_layout == "random":
            return [CctvPose(eye=p.eye.copy(), target=p.target.copy(), fov_y=p.fov_y) for p in self.random_poses]
        fx, fy, fz = self.camera_focus
        target = np.array([fx * self.width, fy, fz])
        if self.camera_layout == "surround":
            x_lo, x_hi = self.surround_x_margin, self.width - self.surround_x_margin
            z_lo, z_hi = self.surround_z_range
            eyes = [
                np.array([x_lo, self.camera_height, z_lo]),
                np.array([x_hi, self.camera_height, z_lo]),
                np.array([x_lo, self.camera_height, z_hi]),
                np.array([x_hi, self.camera_height, z_hi]),
            ]
            return [CctvPose(eye=e, target=target.copy(), fov_y=self.camera_fov_y) for e in eyes]
        if self.camera_layout != "one_sided":
            raise ValueError(f"unknown camera_layout: {self.camera_layout}")
        return [
            CctvPose(eye=np.array([f * self.width, self.camera_height, self.camera_z]),
                     target=target.copy(), fov_y=self.camera_fov_y)
            for f in self.camera_x_fracs
        ]

    def render_cctv(self, pose: CctvPose, frame_buffer=None, render_agent: bool = True):
        """RGB image (H, W, 3) uint8 of one CCTV."""
        return self.render_camera(pose.eye, pose.target, frame_buffer=frame_buffer or self.vis_fb,
                                  fov_y=pose.fov_y, render_agent=render_agent)

    def step(self, action):
        raise NotImplementedError("FarCctvWalk is driven by StochasticForwardWalker, not actions")


# ===================================================================== walker
@dataclass
class WalkerConfig:
    """Parameters of the stochastic forward walk. Units: metres, radians, frames.

    goal_dir      : mean heading (-pi/2 = +z = away from the cameras).
    omega_decay   : AR(1) factor of the turn rate, keeps turns smooth.
    omega_noise   : std of the random turn-rate kick per frame.
    goal_gain     : pull of the heading back to goal_dir per frame.
    omega_max     : turn-rate limit per frame.
    v0_range      : initial speed range (per frame).
    accel_range   : per-agent mean acceleration range (per frame^2).
    accel_noise   : std of the acceleration noise per frame.
    v_max         : speed limit (per frame).
    avoid_radius  : obstacles closer than this push the heading away.
    avoid_gain    : strength of that push.
    """

    goal_dir: float = -math.pi / 2
    omega_decay: float = 0.85
    omega_noise: float = 0.04
    goal_gain: float = 0.025
    omega_max: float = 0.22
    v0_range: Tuple[float, float] = (0.20, 0.30)
    accel_range: Tuple[float, float] = (0.0012, 0.0022)
    accel_noise: float = 0.0010
    v_max: float = 0.45
    avoid_radius: float = 3.5
    avoid_gain: float = 0.14
    wall_margin: float = 4.5


def wrap_angle(a):
    """Map an angle (or array of angles) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class StochasticForwardWalker:
    """Continuous random walk with a forward drift and growing speed.

    Per agent i and frame t (all angles in radians, speeds in m/frame):

        e_t      = wrap(goal_dir - theta_t)                     heading error
        omega_t+1 = decay * omega_t + noise * N(0,1)
                    + goal_gain * e_t + avoid_t                  smooth turn rate
        theta_t+1 = theta_t + clip(omega_t+1, +-omega_max)
        v_t+1    = clip(v_t + a_i + accel_noise * N(0,1), 0, v_max)
        p_t+1    = p_t + v_t+1 * (cos theta, -sin theta)        in (x, z)

    a_i > 0 is a per-agent mean acceleration, so every agent speeds up.
    `avoid_t` turns away from walls, scenery and other agents in front.
    """

    env: FarCctvWalk
    cfg: WalkerConfig
    rng: np.random.Generator
    omega: np.ndarray = field(init=False)
    speed: np.ndarray = field(init=False)
    accel_mean: np.ndarray = field(init=False)

    def __post_init__(self):
        n = len(self.env.agents)
        self.omega = np.zeros(n)
        self.speed = self.rng.uniform(*self.cfg.v0_range, size=n)
        self.accel_mean = self.rng.uniform(*self.cfg.accel_range, size=n)

    # -------------------------------------------------------------- helpers
    def _obstacles(self, agent) -> List[Tuple[np.ndarray, float]]:
        """(xz centre, radius) of every entity this agent must avoid."""
        others = [a for a in self.env.agents if a is not agent]
        return [(e.pos[[0, 2]], e.radius) for e in self.env.scenery + others]

    def _avoid_turn(self, agent, theta: float) -> float:
        """Turn-rate bias (rad/frame) away from obstacles and walls ahead.

        For an obstacle at bearing beta (relative to the heading) and free
        distance d < R, it adds  -sign(beta) * gain * (1 - d / R) * cos(beta).
        Only obstacles in front (|beta| < pi/2) count.
        """
        cfg, p = self.cfg, agent.pos[[0, 2]]
        heading = np.array([math.cos(theta), -math.sin(theta)])
        turn = 0.0

        # 1. Scenery and other agents.
        for c, r in self._obstacles(agent):
            rel = c - p
            d = float(np.linalg.norm(rel)) - r - agent.radius
            if d >= cfg.avoid_radius:
                continue
            # Bearing in MiniWorld's angle convention (counter-clockwise from +x, z flipped).
            beta = float(wrap_angle(math.atan2(-rel[1], rel[0]) - theta))
            if abs(beta) >= math.pi / 2:
                continue
            side = -1.0 if beta > 0 else 1.0
            turn += side * cfg.avoid_gain * (1 - max(d, 0.0) / cfg.avoid_radius) * math.cos(beta)

        # 2. Side walls (x = 0 and x = width). Inside wall_margin, when the agent
        #    walks toward the wall, turn toward the wall's inward normal:
        #    turn += 2 * gain * (1 - d / margin) * toward * sign(wrap(normal_dir - theta)).
        #    normal_dir is 0 for the x = 0 wall (+x) and pi for the x = width wall (-x).
        for wall_x, inward_x, normal_dir in ((0.0, 1.0, 0.0), (self.env.width, -1.0, math.pi)):
            d = abs(p[0] - wall_x) - agent.radius
            toward = -inward_x * heading[0]         # > 0 when walking at this wall
            if d < cfg.wall_margin and toward > 0:
                sign = 1.0 if float(wrap_angle(normal_dir - theta)) > 0 else -1.0
                turn += 2 * cfg.avoid_gain * (1 - max(d, 0.0) / cfg.wall_margin) * toward * sign
        return turn

    def _collides(self, agent, pos_xz: np.ndarray) -> bool:
        """True when `agent` at `pos_xz` overlaps a wall, scenery or an agent."""
        r, env = agent.radius, self.env
        if (pos_xz[0] - r < 0 or pos_xz[1] - r < 0
                or pos_xz[0] + r > env.width or pos_xz[1] + r > env.length):
            return True
        return any(np.linalg.norm(c - pos_xz) < r + cr for c, cr in self._obstacles(agent))

    # ----------------------------------------------------------------- step
    def step(self) -> dict:
        """Advance every agent by one frame. Returns per-agent step values."""
        cfg = self.cfg
        n = len(self.env.agents)
        out = dict(speed=np.zeros(n), accel=np.zeros(n), omega=np.zeros(n), blocked=np.zeros(n, bool))
        for i, agent in enumerate(self.env.agents):
            theta = float(agent.dir)

            # 1. Turn rate: AR(1) noise + pull to goal_dir + obstacle avoidance.
            err = float(wrap_angle(cfg.goal_dir - theta))
            omega = (cfg.omega_decay * self.omega[i]
                     + cfg.omega_noise * self.rng.standard_normal()
                     + cfg.goal_gain * err
                     + self._avoid_turn(agent, theta))
            omega = float(np.clip(omega, -cfg.omega_max, cfg.omega_max))
            theta = float(wrap_angle(theta + omega))

            # 2. Speed: mean acceleration a_i plus noise, clipped to [0, v_max].
            v_old = self.speed[i]
            v = float(np.clip(v_old + self.accel_mean[i] + cfg.accel_noise * self.rng.standard_normal(),
                              0.0, cfg.v_max))

            # 3. Move along the new heading. On a collision try half the step;
            #    if that also collides, stay and brake.
            heading = np.array([math.cos(theta), -math.sin(theta)])
            p = agent.pos[[0, 2]]
            blocked = False
            for scale in (1.0, 0.5):
                new_p = p + scale * v * heading
                if not self._collides(agent, new_p):
                    v *= scale
                    break
            else:
                new_p, v, blocked = p, 0.5 * v, True

            agent.pos = np.array([new_p[0], 0.0, new_p[1]])
            agent.dir = theta
            self.omega[i], self.speed[i] = omega, v
            out["speed"][i], out["accel"][i], out["omega"][i] = v, v - v_old, omega
            out["blocked"][i] = blocked
        return out
