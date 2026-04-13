"""Post-hoc deterministic evaluation of a scratch_ppo run.

Writes <run_dir>/eval.json with the metric schema mirroring PROJECT_PLAN.md §5
so numbers are directly comparable to scripted-expert eval.

Usage:
    python -m scratch_ppo.eval --run scratch_ppo/runs/default_seed0_cpu
    python -m scratch_ppo.eval --run <dir> --n-episodes 100
"""
import argparse
import json
from pathlib import Path

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

import drone_env  # registers DroneNav2D-v0  # noqa: F401
from scratch_ppo import reward_wrappers


def evaluate(run_dir: Path, n_episodes: int, seed_base: int) -> dict:
    config = json.loads((run_dir / "config.json").read_text())

    ckpt = run_dir / "checkpoints" / "best_model.zip"
    if not ckpt.exists():
        ckpt = run_dir / "final_model.zip"
    model = PPO.load(str(ckpt), device="cpu")

    env = gym.make("DroneNav2D-v0", reward_mode=config.get("reward_mode", "dense"))
    wrapper_name = config.get("reward_wrapper")
    if wrapper_name is not None:
        cls = getattr(reward_wrappers, wrapper_name)
        env = cls(env)

    by_goal: dict = {}
    successes = collisions = timeouts = 0
    lengths, returns, path_lens, min_clears = [], [], [], []

    for i in range(n_episodes):
        obs, info = env.reset(seed=seed_base + i)
        goal_key = tuple(np.round(info["goal"], 2).tolist())
        g = by_goal.setdefault(str(goal_key), {"n": 0, "success": 0, "collision": 0, "timeout": 0})
        g["n"] += 1

        done = trunc = False
        ep_ret = 0.0
        ep_len = 0
        prev = info["pos"].copy()
        path = 0.0
        mc = float("inf")

        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, trunc, info = env.step(action)
            ep_ret += float(r)
            ep_len += 1
            pos = info["pos"]
            path += float(np.linalg.norm(pos - prev))
            prev = pos
            mc = min(mc, float(info["lidar"].min()))

        lengths.append(ep_len)
        returns.append(ep_ret)
        path_lens.append(path)
        min_clears.append(mc)

        if info.get("goal_reached"):
            successes += 1
            g["success"] += 1
        elif info.get("collision"):
            collisions += 1
            g["collision"] += 1
        else:
            timeouts += 1
            g["timeout"] += 1

    out = {
        "n_episodes": n_episodes,
        "seed_base": seed_base,
        "checkpoint": ckpt.name,
        "success_rate": successes / n_episodes,
        "collision_rate": collisions / n_episodes,
        "timeout_rate": timeouts / n_episodes,
        "mean_episode_length": float(np.mean(lengths)),
        "std_episode_length": float(np.std(lengths)),
        "mean_total_reward": float(np.mean(returns)),
        "std_total_reward": float(np.std(returns)),
        "mean_path_length_m": float(np.mean(path_lens)),
        "mean_min_clearance_m": float(np.mean(min_clears)),
        "per_goal": by_goal,
    }
    (run_dir / "eval.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="path to scratch_ppo/runs/<run_id>")
    p.add_argument("--n-episodes", type=int, default=100)
    p.add_argument("--seed-base", type=int, default=100_000)
    args = p.parse_args()
    out = evaluate(Path(args.run), args.n_episodes, args.seed_base)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
