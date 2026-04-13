"""Tangent-scoped reward wrappers for scratch_ppo experiments.

Empty by default. If training diagnostics indicate reward imbalance is
blocking convergence, a specific RewardWrapper subclass gets added HERE
(not in drone_env/) after user approval. See scratch_ppo/PLAN.md policy.

Any new wrapper must subclass gym.RewardWrapper and not mutate the base env.
"""
import gymnasium as gym  # noqa: F401
