"""Verification tests for DroneNav2DEnv."""
import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import drone_env  # registers DroneNav2D-v0
from drone_env.env import DroneNav2DEnv, V_MAX, DT, K_PROGRESS, TIME_PENALTY


def test_gymnasium_check_env():
    env = DroneNav2DEnv()
    check_env(env, skip_render_check=True)


def test_make_and_spaces():
    env = gym.make("DroneNav2D-v0")
    assert env.observation_space.shape == (8,)
    assert env.action_space.shape == (2,)
    env.close()


def test_no_nan_over_1000_steps():
    env = DroneNav2DEnv()
    env.reset(seed=0)
    for _ in range(1000):
        a = env.action_space.sample()
        obs, r, term, trunc, _ = env.step(a)
        assert not np.isnan(obs).any() and not np.isinf(obs).any()
        assert not np.isnan(r) and not np.isinf(r)
        assert obs.shape == (8,) and obs.dtype == np.float32
        if term or trunc:
            env.reset()


def test_obs_bounds_strict():
    """Every obs component over 1000 random steps must lie in [-1, 1]."""
    env = DroneNav2DEnv()
    env.reset(seed=1)
    for _ in range(1000):
        a = env.action_space.sample()
        obs, _, term, trunc, _ = env.step(a)
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0), f"obs out of bounds: {obs}"
        if term or trunc:
            env.reset()


def test_seed_reproducibility():
    e1 = DroneNav2DEnv()
    e2 = DroneNav2DEnv()
    o1, _ = e1.reset(seed=42)
    o2, _ = e2.reset(seed=42)
    np.testing.assert_array_equal(o1, o2)
    a = np.array([0.5, 0.3], dtype=np.float32)
    r1 = e1.step(a)
    r2 = e2.step(a)
    np.testing.assert_array_equal(r1[0], r2[0])
    assert r1[1] == r2[1]


def test_both_reward_modes_run():
    for mode in ("dense", "sparse"):
        env = DroneNav2DEnv(reward_mode=mode)
        env.reset(seed=0)
        for _ in range(50):
            a = env.action_space.sample()
            _, r, term, trunc, _ = env.step(a)
            assert not np.isnan(r)
            if term or trunc:
                env.reset()


def test_first_step_reward_bounded():
    """First-step dense reward (non-terminal) must be bounded by ~v_max*dt*k_progress + |time_penalty|.

    If this blows up, prev_dist_to_goal is not being reset against the NEW goal — step 1
    is comparing distances to two different goals, biasing every trajectory's initial signal.
    """
    bound = V_MAX * DT * K_PROGRESS + TIME_PENALTY + 1e-5  # ~0.11
    env = DroneNav2DEnv(reward_mode="dense")
    for seed in range(50):  # sample enough resets to cover all 4 goals multiple times
        env.reset(seed=seed)
        # Small, non-terminal action.
        a = np.array([0.1, 0.0], dtype=np.float32)
        _, r, term, _, _ = env.step(a)
        if not term:
            assert abs(r) <= bound, f"seed={seed}: first-step reward {r} exceeds bound {bound}"


def test_goal_randomization_uniform():
    """Over 200 resets, all 4 goals sampled within ~±20% of uniform (50 expected each)."""
    env = DroneNav2DEnv()
    counts = {}
    for seed in range(200):
        _, info = env.reset(seed=seed)
        g = tuple(info["goal"].tolist())
        counts[g] = counts.get(g, 0) + 1
    assert len(counts) == 4, f"expected 4 distinct goals, got {len(counts)}"
    for g, n in counts.items():
        assert 40 <= n <= 60, f"goal {g} sampled {n}/200 times (outside 40-60 band)"
