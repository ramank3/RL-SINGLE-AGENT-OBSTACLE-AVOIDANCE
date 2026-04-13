"""PPOConfig dataclass and preset configs for scratch_ppo."""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import json


@dataclass
class PPOConfig:
    name: str = "default"

    total_timesteps: int = 500_000
    n_envs: int = 16
    reward_mode: str = "dense"
    reward_wrapper: Optional[str] = None  # class name in reward_wrappers.py, or None
    device: str = "cpu"
    policy: str = "MlpPolicy"

    # SB3 PPO hyperparameters (mirror SB3 defaults; do NOT change without user approval)
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    normalize_reward: bool = True
    eval_freq: int = 10_000
    n_eval_episodes: int = 20
    checkpoint_freq: int = 50_000

    def sb3_kwargs(self) -> dict:
        return dict(
            learning_rate=self.learning_rate,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            n_epochs=self.n_epochs,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            clip_range=self.clip_range,
            ent_coef=self.ent_coef,
            vf_coef=self.vf_coef,
            max_grad_norm=self.max_grad_norm,
        )

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "PPOConfig":
        return cls(**json.loads(path.read_text()))


PRESETS = {
    "default": PPOConfig(),
    "smoke": PPOConfig(
        name="smoke",
        total_timesteps=5_000,
        n_envs=4,
        eval_freq=2_000,
        n_eval_episodes=5,
        checkpoint_freq=2_500,
    ),
}


def get(name: str) -> PPOConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown config {name!r}; known: {sorted(PRESETS)}")
    return PRESETS[name]
