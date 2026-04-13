"""Shared scaffolding for expert data collection.

Expert protocol
---------------
An expert is a class with:
    name: str                                       # class attr
    __init__(self, world=None)                      # optional world reference
    reset(self, obs, info) -> None                  # per-episode state init
    act(self, obs, info) -> np.ndarray (shape (2,)) # action in action_space

Experts that should be sensor-explainable (e.g. reactive_pf) deliberately
ignore `world` and use only `obs`. This is a convention, not enforced here.

make_env() and run_episode() are the only shared utilities — collect.py and
visualize_trajectory.py both consume run_episode output.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np
import gymnasium as gym

import drone_env  # registers DroneNav2D-v0


@dataclass
class EpisodeResult:
    obs: np.ndarray              # (T+1, 8) float32
    acts: np.ndarray             # (T, 2)   float32
    goal: np.ndarray             # (2,)     float32 — logged for visualizer
    seed: int
    length: int                  # T
    termination: str             # "goal" | "collision" | "timeout"

    @property
    def success(self) -> bool:
        return self.termination == "goal"


def make_env(reward_mode: str = "dense"):
    """Make the registered env (TimeLimit wrapper included, max_episode_steps=200)."""
    return gym.make("DroneNav2D-v0", reward_mode=reward_mode)


def run_episode(env, expert, seed: int) -> EpisodeResult:
    """Run one episode of `expert` in `env` with `seed`.

    Expert gets (obs, info) each step and returns an action. Action is clipped
    to action_space by the env's step(); we do not re-clip here.
    """
    obs, info = env.reset(seed=seed)
    expert.reset(obs, info)

    obs_list = [np.asarray(obs, dtype=np.float32)]
    act_list = []
    goal = info["goal"].copy()

    terminated = False
    truncated = False
    last_info = info
    while not (terminated or truncated):
        action = np.asarray(expert.act(obs, info), dtype=np.float32)
        obs, _reward, terminated, truncated, info = env.step(action)
        obs_list.append(np.asarray(obs, dtype=np.float32))
        act_list.append(action.copy())
        last_info = info

    if terminated and last_info.get("goal_reached", False):
        termination = "goal"
    elif terminated and last_info.get("collision", False):
        termination = "collision"
    elif truncated:
        termination = "timeout"
    else:
        termination = "unknown"

    return EpisodeResult(
        obs=np.stack(obs_list, axis=0),
        acts=np.stack(act_list, axis=0) if act_list else np.zeros((0, 2), dtype=np.float32),
        goal=goal.astype(np.float32),
        seed=seed,
        length=len(act_list),
        termination=termination,
    )


def episode_to_trajectory(ep: EpisodeResult):
    """Convert an EpisodeResult to an imitation.data.types.Trajectory."""
    from imitation.data.types import Trajectory
    return Trajectory(
        obs=ep.obs,
        acts=ep.acts,
        infos=None,
        terminal=(ep.termination != "timeout"),
    )
