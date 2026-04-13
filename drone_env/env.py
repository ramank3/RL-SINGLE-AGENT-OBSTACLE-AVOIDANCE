"""DroneNav2DEnv — 2D holonomic drone, goal-reaching with lidar obstacle avoidance."""
from typing import Optional
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .world import default_world
from .sensors import cast_rays

# Physical / kinematic constants (Crazyflie-appropriate).
V_MAX = 1.0          # m/s
DT = 0.1             # s
MAX_RANGE = 3.0      # m — lidar max
LIDAR_ANGLES = np.array([0.0, np.pi / 2, np.pi, 3.0 * np.pi / 2], dtype=np.float64)

# Dense-reward constants.
K_PROGRESS = 1.0
TIME_PENALTY = 0.01
GOAL_BONUS = 10.0
COLLISION_PENALTY = 10.0


class DroneNav2DEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None, reward_mode: str = "dense"):
        super().__init__()
        assert reward_mode in ("dense", "sparse")
        self.render_mode = render_mode
        self.reward_mode = reward_mode
        self._world = default_world()

        # 8-dim normalized observation: [dx/(2W), dy/(2H), vx/v_max, vy/v_max, lidar/max_range * 4]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(8,), dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-V_MAX, high=V_MAX, shape=(2,), dtype=np.float32,
        )

        self._pos = np.zeros(2, dtype=np.float32)
        self._vel = np.zeros(2, dtype=np.float32)
        self._goal = np.zeros(2, dtype=np.float32)
        self._prev_dist_to_goal = 0.0
        self._last_lidar = np.full(4, MAX_RANGE, dtype=np.float32)
        self._renderer = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        w = self._world

        # Sample one of the 4 fixed goals uniformly.
        goal_idx = int(self.np_random.integers(0, len(w.goals)))
        self._goal = w.goals[goal_idx].copy()

        # Start + jitter.
        jitter = self.np_random.uniform(-w.start_jitter, w.start_jitter, size=2).astype(np.float32)
        self._pos = (w.start + jitter).astype(np.float32)
        self._vel = np.zeros(2, dtype=np.float32)

        # After sampling the new goal and applying start jitter,
        # recompute prev_dist_to_goal against the NEW goal before step() ever runs.
        # Otherwise step 1's progress reward compares distances to two different goals,
        # biasing every trajectory's initial reward signal.
        self._prev_dist_to_goal = float(np.linalg.norm(self._pos - self._goal))

        self._last_lidar = cast_rays(self._pos, LIDAR_ANGLES, w, MAX_RANGE)
        return self._get_obs(), self._get_info(goal_idx=goal_idx)

    def step(self, action):
        w = self._world
        action = np.clip(np.asarray(action, dtype=np.float32), -V_MAX, V_MAX)
        self._vel = action
        self._pos = self._pos + action * DT

        # Boundary hit = collision (clip position to keep state valid).
        r = w.drone_radius
        hit_bound = (
            self._pos[0] < w.xmin + r or self._pos[0] > w.xmax - r
            or self._pos[1] < w.ymin + r or self._pos[1] > w.ymax - r
        )
        self._pos = np.clip(
            self._pos,
            [w.xmin + r, w.ymin + r],
            [w.xmax - r, w.ymax - r],
        ).astype(np.float32)

        # Obstacle collision.
        hit_obstacle = False
        for obs in w.obstacles:
            if np.linalg.norm(self._pos - np.array([obs.x, obs.y])) < r + obs.r:
                hit_obstacle = True
                break
        collision = hit_bound or hit_obstacle

        # Goal check.
        dist_to_goal = float(np.linalg.norm(self._pos - self._goal))
        goal_reached = dist_to_goal < w.goal_radius

        # Reward.
        # Dense shaping is potential-based (Ng, Harada, Russell 1999) with Phi(s)=-dist_to_goal,
        # gamma=1: preserves optimal policy, progress term is path-length-invariant.
        if self.reward_mode == "dense":
            progress = self._prev_dist_to_goal - dist_to_goal
            reward = progress * K_PROGRESS - TIME_PENALTY
            if goal_reached:
                reward += GOAL_BONUS
            elif collision:
                reward -= COLLISION_PENALTY
        else:  # sparse
            reward = 1.0 if goal_reached else (-1.0 if collision else 0.0)

        self._prev_dist_to_goal = dist_to_goal
        self._last_lidar = cast_rays(self._pos, LIDAR_ANGLES, w, MAX_RANGE)

        terminated = bool(goal_reached or collision)
        truncated = False  # gymnasium.TimeLimit wrapper handles truncation via register()
        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            self._get_info(goal_reached=goal_reached, collision=collision,
                           dist_to_goal=dist_to_goal),
        )

    def _get_obs(self) -> np.ndarray:
        w = self._world
        d_goal = self._goal - self._pos
        return np.array([
            d_goal[0] / (2.0 * w.width),
            d_goal[1] / (2.0 * w.height),
            self._vel[0] / V_MAX,
            self._vel[1] / V_MAX,
            self._last_lidar[0] / MAX_RANGE,
            self._last_lidar[1] / MAX_RANGE,
            self._last_lidar[2] / MAX_RANGE,
            self._last_lidar[3] / MAX_RANGE,
        ], dtype=np.float32)

    def _get_info(self, **kwargs) -> dict:
        info = {
            "pos": self._pos.copy(),
            "goal": self._goal.copy(),
            "lidar": self._last_lidar.copy(),
        }
        info.update(kwargs)
        return info

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .render import PygameRenderer
            self._renderer = PygameRenderer(self._world, self.render_mode)
        return self._renderer.draw(self._pos, self._goal, self._last_lidar, LIDAR_ANGLES)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
