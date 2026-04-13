"""Single-run PPO training on DroneNav2D-v0.

Usage:
    python -m scratch_ppo.train --config smoke --seed 0
    python -m scratch_ppo.train --config default --seed 0 --device cpu
    CUDA_VISIBLE_DEVICES=1 python -m scratch_ppo.train --config default --seed 0 --device cuda
"""
import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

import drone_env  # registers DroneNav2D-v0  # noqa: F401
from scratch_ppo.config import PPOConfig, get as get_config
from scratch_ppo import reward_wrappers


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_env_fn(reward_mode: str, wrapper_name: Optional[str], seed: int):
    def _thunk():
        env = gym.make("DroneNav2D-v0", reward_mode=reward_mode)
        if wrapper_name is not None:
            cls = getattr(reward_wrappers, wrapper_name)
            env = cls(env)
        env.reset(seed=seed)
        return env
    return _thunk


def build_training_env(config: PPOConfig, seed: int):
    env_fns = [_make_env_fn(config.reward_mode, config.reward_wrapper, seed + i)
               for i in range(config.n_envs)]
    env = SubprocVecEnv(env_fns) if config.n_envs > 1 else DummyVecEnv(env_fns)
    env = VecMonitor(env)
    if config.normalize_reward:
        env = VecNormalize(env, norm_obs=False, norm_reward=True)
    return env


def build_eval_env(config: PPOConfig, seed: int):
    env = DummyVecEnv([_make_env_fn(config.reward_mode, config.reward_wrapper, seed)])
    env = VecMonitor(env)
    if config.normalize_reward:
        # SB3 EvalCallback expects training and eval envs to have matching wrapper
        # types when VecNormalize is on. training=False freezes stats; norm_reward=False
        # keeps eval rewards unnormalized so episode returns stay interpretable.
        env = VecNormalize(env, norm_obs=False, norm_reward=False, training=False)
    return env


def render_learning_curve(run_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tb_dir = run_dir / "tb"
    if not tb_dir.exists():
        return
    subdirs = sorted([d for d in tb_dir.iterdir() if d.is_dir()])
    if not subdirs:
        return
    ea = EventAccumulator(str(subdirs[0]), size_guidance={"scalars": 10_000})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))

    plots = [
        ("rollout/ep_rew_mean",  "Episode reward (train, normalized if VecNormalize on)"),
        ("rollout/ep_len_mean",  "Episode length (train)"),
        ("train/entropy_loss",   "Entropy loss"),
        ("train/value_loss",     "Value loss"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for (tag, title), ax in zip(plots, axes.flatten()):
        if tag in tags:
            events = ea.Scalars(tag)
            ax.plot([e.step for e in events], [e.value for e in events])
        ax.set_title(title)
        ax.set_xlabel("steps")
        ax.grid(True, alpha=0.3)
    fig.suptitle(run_dir.name)
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curve.png", dpi=100)
    plt.close(fig)


def final_eval(model, eval_env, n_episodes: int) -> dict:
    """Quick deterministic eval at end of training.
    The more thorough metrics (path length, per-goal breakdown, etc.)
    live in scratch_ppo/eval.py."""
    successes = collisions = timeouts = 0
    lengths = []
    returns = []
    for _ in range(n_episodes):
        obs = eval_env.reset()
        done = [False]
        ep_ret = 0.0
        ep_len = 0
        last_info = {}
        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, info = eval_env.step(action)
            ep_ret += float(r[0])
            ep_len += 1
            last_info = info[0]
        lengths.append(ep_len)
        returns.append(ep_ret)
        if last_info.get("goal_reached"):
            successes += 1
        elif last_info.get("collision"):
            collisions += 1
        else:
            timeouts += 1
    return {
        "n_episodes": n_episodes,
        "success_rate": successes / n_episodes,
        "collision_rate": collisions / n_episodes,
        "timeout_rate": timeouts / n_episodes,
        "mean_episode_length": float(np.mean(lengths)),
        "std_episode_length": float(np.std(lengths)),
        "mean_total_reward": float(np.mean(returns)),
        "std_total_reward": float(np.std(returns)),
    }


def _git_sha() -> Optional[str]:
    import subprocess
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent.parent, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return None


def train(config: PPOConfig, seed: int, run_dir: Path, device: str) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seeds(seed)

    env = build_training_env(config, seed=seed)
    eval_env = build_eval_env(config, seed=seed + 1_000_000)

    model = PPO(
        config.policy, env,
        seed=seed,
        device=device,
        tensorboard_log=str(run_dir / "tb"),
        verbose=1,
        **config.sb3_kwargs(),
    )

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(run_dir / "checkpoints"),
            log_path=str(run_dir / "eval_log"),
            eval_freq=max(config.eval_freq // max(config.n_envs, 1), 1),
            n_eval_episodes=config.n_eval_episodes,
            deterministic=True,
            render=False,
        ),
        CheckpointCallback(
            save_freq=max(config.checkpoint_freq // max(config.n_envs, 1), 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
        ),
    ]

    config_rec = {**asdict(config), "seed": seed, "device": device, "git_sha": _git_sha()}
    (run_dir / "config.json").write_text(json.dumps(config_rec, indent=2))

    t0 = time.time()
    model.learn(total_timesteps=config.total_timesteps, callback=callbacks)
    wallclock = time.time() - t0

    model.save(str(run_dir / "final_model.zip"))
    if config.normalize_reward:
        env.save(str(run_dir / "vec_normalize.pkl"))

    try:
        metrics = final_eval(model, eval_env, n_episodes=config.n_eval_episodes)
    except Exception as e:
        metrics = {"error": f"{type(e).__name__}: {e}"}
    (run_dir / "eval.json").write_text(json.dumps(metrics, indent=2))

    summary = {
        "run_id": run_dir.name,
        "config_name": config.name,
        "seed": seed,
        "device": device,
        "total_timesteps": config.total_timesteps,
        "wallclock_sec": round(wallclock, 2),
        "steps_per_sec": round(config.total_timesteps / wallclock, 2) if wallclock > 0 else None,
        "final_eval_success_rate": metrics.get("success_rate"),
        "final_eval_mean_return": metrics.get("mean_total_reward"),
        "git_sha": _git_sha(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    try:
        render_learning_curve(run_dir)
    except Exception as e:
        print(f"[train] learning_curve render failed: {e}")

    env.close()
    eval_env.close()
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="override config.device (cpu|cuda|auto)")
    p.add_argument("--total-timesteps", type=int, default=None, help="override config.total_timesteps")
    p.add_argument("--run-dir", default=None)
    args = p.parse_args()

    config = get_config(args.config)
    if args.total_timesteps is not None:
        config = PPOConfig(**{**asdict(config), "total_timesteps": args.total_timesteps})

    device = args.device or config.device
    run_id = f"{config.name}_seed{args.seed}_{device}"
    run_dir = Path(args.run_dir) if args.run_dir else Path(__file__).parent / "runs" / run_id

    summary = train(config, seed=args.seed, run_dir=run_dir, device=device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
