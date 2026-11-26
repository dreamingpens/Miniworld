#!/usr/bin/env python3
"""Generate one pickplace episode with a configurable carried-box height.

This is a wrapper around ``scripts/generate_pickplace_episode.py``. It does NOT
edit ``miniworld/`` or the episode generator, so the source hashes recorded in
``out/pickplace_5k_500/manifest.json`` stay valid.

Why only the height (Y) changes
-------------------------------
``MiniWorldEnv.intersect`` ignores Y. Collision, pickup reach, and the
BlockMover policy use only the XZ position of the carried box. If we change
only the Y lift, the same seed gives the same actions and the same XZ
trajectory. Only the rendered frames change. This gives a clean A/B
comparison between carry heights.

Carry pose (per agent ``a`` holding box ``b``)
----------------------------------------------
    d      = 1.05 * (r_a + r_b + max_forward_step)          # unchanged
    xz     = agent_xz + d * dir_vec_xz                       # unchanged
    y_base = carry_base_y(a, b)                              # this script

Modes for ``y_base``:
    legacy   : max(cam_height - box_height - 0.3, 0)  -> 0.5 for the 5k/500 data
    fixed    : the value given by --carry-base-y
"""

import argparse
import sys

import numpy as np

# The import order matters: generate_pickplace_episode imports generate_videos
# first, and that module configures headless OpenGL before MiniWorld loads.
import scripts.generate_pickplace_episode as episode
from miniworld.math import Y_VEC
from miniworld.miniworld import MiniWorldEnv


# Base height (Y of the box bottom) of a carried box. None means "legacy".
CARRY_BASE_Y = None


def carry_base_y(agent, ent):
    """Return the Y of the carried box bottom.

    Args:
        agent: the agent that holds the box (uses ``cam_height``).
        ent:   the carried entity (uses ``height``).
    Returns:
        float, the base height in world units.
    """
    if CARRY_BASE_Y is None:
        # Legacy formula from MiniWorldEnv._get_carry_pos.
        return max(agent.cam_height - ent.height - 0.3, 0)
    return float(CARRY_BASE_Y)


def patched_get_carry_pos(self, agent_pos, ent, agent=None):
    """Replacement for MiniWorldEnv._get_carry_pos with a configurable Y.

    Args:
        agent_pos: (3,) candidate agent position.
        ent:       carried entity.
        agent:     holding agent (default: self.agent).
    Returns:
        (3,) world position of the carried box.
    """
    agent = self.agent if agent is None else agent

    # --- XZ: identical to the original (keeps collisions and policy unchanged)
    dist = agent.radius + ent.radius + self.max_forward_step
    pos = agent_pos + agent.dir_vec * 1.05 * dist

    # --- Y: only this part differs from the original
    return pos + Y_VEC * carry_base_y(agent, ent)


def patched_audit(world, objects, previous, current, frame):
    """Run the original audit with the Y term of the expected carry pose changed.

    The original audit hard-codes the legacy Y formula. We temporarily subtract
    the Y difference (new - legacy) from carried boxes, call the original audit,
    and then return. The XZ, heading, ownership, and unheld-object checks are
    unchanged.
    """
    if CARRY_BASE_Y is None:
        return ORIGINAL_AUDIT(world, objects, previous, current, frame)

    # --- Build a copy of the state where carried boxes have the legacy Y
    shifted = {k: v.copy() for k, v in current.items()}
    for i, agent in enumerate(world.agents):
        held = int(current["carrying_ids"][i])
        if held < 0:
            continue
        legacy_y = max(agent.cam_height - objects[held].height - 0.3, 0)
        new_y = carry_base_y(agent, objects[held])
        # Check the stored Y against the new rule before we shift it.
        episode.require(abs(current["object_pos"][held, 1] - new_y) <= episode.EPS,
                        f"incorrect carry height at frame {frame}")
        shifted["object_pos"][held, 1] += legacy_y - new_y

    # --- Shift the previous state in the same way so unheld-object checks match
    shifted_prev = None
    if previous is not None:
        shifted_prev = {k: v.copy() for k, v in previous.items()}
        for i, agent in enumerate(world.agents):
            held = int(previous["carrying_ids"][i])
            if held >= 0:
                legacy_y = max(agent.cam_height - objects[held].height - 0.3, 0)
                shifted_prev["object_pos"][held, 1] += legacy_y - carry_base_y(agent, objects[held])
    return ORIGINAL_AUDIT(world, objects, shifted_prev, shifted, frame)


ORIGINAL_AUDIT = episode.audit


def main():
    global CARRY_BASE_Y
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--carry-base-y", type=float, default=None,
                        help="Y of the carried box bottom; omit for the legacy 5k/500 rule")
    args, rest = parser.parse_known_args()
    if args.carry_base_y is not None and args.carry_base_y < 0:
        parser.error("--carry-base-y must be nonnegative")
    CARRY_BASE_Y = args.carry_base_y

    # --- Install the patches before any environment is built
    MiniWorldEnv._get_carry_pos = patched_get_carry_pos
    episode.audit = patched_audit

    # --- Delegate to the unchanged episode generator CLI
    sys.argv = [sys.argv[0], "--output", args.output, "--seed", str(args.seed), *rest]
    return episode.main()


if __name__ == "__main__":
    raise SystemExit(main())
