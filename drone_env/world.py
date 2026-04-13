"""World definition: bounds, obstacles, goals, start position."""
from dataclasses import dataclass, field
import numpy as np

# Arena dimensions (single source of truth; default_world() uses these,
# and experts import them for obs denormalization).
ARENA_W = 6.0
ARENA_H = 6.0


@dataclass
class Circle:
    x: float
    y: float
    r: float


@dataclass
class World:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    obstacles: list
    goals: np.ndarray
    start: np.ndarray
    start_jitter: float
    drone_radius: float
    goal_radius: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin


def default_world() -> World:
    # 6x6 m arena, Crazyflie-typical indoor lab scale.
    # Obstacles placed to force non-trivial navigation to every goal — no
    # straight-line greedy path from start succeeds for any goal.
    obstacles = [
        Circle(3.0, 3.0, 0.50),  # center block (hits diag to (5.5,5.5))
        Circle(3.0, 1.0, 0.40),  # blocks horizontal path to (5.5,0.5)
        Circle(0.8, 3.0, 0.40),  # blocks vertical path to (0.5,5.5)
        Circle(1.5, 3.5, 0.35),  # blocks path to (3.0,5.5)
        Circle(4.5, 4.5, 0.40),  # extra challenge near (5.5,5.5)
    ]
    goals = np.array([
        [5.5, 5.5],  # far diagonal
        [5.5, 0.5],  # far horizontal
        [0.5, 5.5],  # far vertical
        [3.0, 5.5],  # mid-far
    ], dtype=np.float32)
    return World(
        xmin=0.0, xmax=ARENA_W, ymin=0.0, ymax=ARENA_H,
        obstacles=obstacles,
        goals=goals,
        start=np.array([0.5, 0.5], dtype=np.float32),
        start_jitter=0.2,
        drone_radius=0.15,
        goal_radius=0.25,
    )
