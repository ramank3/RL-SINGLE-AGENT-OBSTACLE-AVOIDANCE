"""Render one expert trajectory as a static matplotlib plot.

Replays the trajectory through a fresh env seeded identically, which gives
exact positions + lidar beam geometry at every step. Obstacles/goal/start
come from the same seeded env.

Usage:
    PYTHONPATH=. python scripts/visualize_trajectory.py \
        --dataset expert_data/reactive_pf.npz --episode 0 \
        [--lidar-every 5] [--out /tmp/traj.png]

Beams at MAX_RANGE render in light gray; beams below MAX_RANGE (i.e. actually
sensing something) render in red. This is the key visual — the drone should
only deflect in frames where at least one beam is red.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from imitation.data import serialize

from experts.common import make_env
from drone_env.env import MAX_RANGE, LIDAR_ANGLES


def _load_seed_for_episode(meta_path: Path, episode_idx: int) -> int:
    with open(meta_path) as f:
        meta = json.load(f)
    seeds = meta.get("success_seeds", [])
    if episode_idx < 0 or episode_idx >= len(seeds):
        raise SystemExit(
            f"Episode {episode_idx} out of range (dataset has {len(seeds)} episodes)."
        )
    return int(seeds[episode_idx])


def replay(env, seed: int, acts: np.ndarray):
    """Replay a sequence of actions through a seeded env.

    Returns positions (T+1, 2), per-step lidar (T+1, 4), goal (2,).
    """
    obs, info = env.reset(seed=seed)
    positions = [info["pos"].copy()]
    lidars = [info["lidar"].copy()]
    goal = info["goal"].copy()

    for a in acts:
        obs, _r, term, trunc, info = env.step(a)
        positions.append(info["pos"].copy())
        lidars.append(info["lidar"].copy())
        if term or trunc:
            break

    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(lidars, dtype=np.float32),
        goal,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True,
                    help="Path to imitation-format trajectories (e.g. expert_data/reactive_pf.npz)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--lidar-every", type=int, default=5,
                    help="Draw lidar beams every N steps (default 5)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Save to path instead of interactive show.")
    args = ap.parse_args()

    # Load trajectory and its seed.
    trajs = serialize.load(args.dataset)
    if args.episode < 0 or args.episode >= len(trajs):
        raise SystemExit(
            f"Episode {args.episode} out of range ({len(trajs)} trajectories in dataset)."
        )
    traj = trajs[args.episode]

    meta_path = args.dataset.parent / f"{args.dataset.stem}_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"Missing meta file {meta_path} (needed for seed lookup).")
    seed = _load_seed_for_episode(meta_path, args.episode)

    env = make_env()
    acts = np.asarray(traj.acts, dtype=np.float32)
    positions, lidars, goal = replay(env, seed=seed, acts=acts)
    world = env.unwrapped._world

    # ---------- plot ----------
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    ax.set_xlim(world.xmin - 0.2, world.xmax + 0.2)
    ax.set_ylim(world.ymin - 0.2, world.ymax + 0.2)

    # Arena bounds.
    ax.plot(
        [world.xmin, world.xmax, world.xmax, world.xmin, world.xmin],
        [world.ymin, world.ymin, world.ymax, world.ymax, world.ymin],
        "k-", lw=1,
    )

    # Obstacles.
    for obs in world.obstacles:
        ax.add_patch(plt.Circle((obs.x, obs.y), obs.r, color="0.5", alpha=0.6))

    # Goal (green disk) + start (blue X).
    ax.add_patch(plt.Circle(tuple(goal), world.goal_radius, color="green", alpha=0.3))
    ax.plot(positions[0, 0], positions[0, 1], "bx", markersize=10, label="start")
    ax.plot(goal[0], goal[1], "g*", markersize=12, label="goal")

    # Drone path.
    ax.plot(positions[:, 0], positions[:, 1], "-", color="C0", lw=1.5, label="path")

    # Lidar beams sampled every N steps.
    beam_dirs = np.array(
        [[np.cos(a), np.sin(a)] for a in LIDAR_ANGLES], dtype=np.float32
    )
    sample_idx = list(range(0, len(positions), max(1, args.lidar_every)))
    if sample_idx[-1] != len(positions) - 1:
        sample_idx.append(len(positions) - 1)

    for t in sample_idx:
        p = positions[t]
        for i in range(4):
            r = float(lidars[t, i])
            active = r < MAX_RANGE - 1e-3
            color = "red" if active else "0.8"
            lw = 0.8 if active else 0.4
            end = p + beam_dirs[i] * r
            ax.plot([p[0], end[0]], [p[1], end[1]], "-", color=color, lw=lw)

    ax.set_title(
        f"{args.dataset.stem} ep={args.episode} seed={seed} "
        f"len={len(acts)} end={'goal' if traj.terminal else 'timeout'}"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if args.out is not None:
        fig.savefig(args.out, dpi=120)
        print(f"[viz] wrote {args.out}")
    else:
        plt.show()
    env.close()


if __name__ == "__main__":
    main()
