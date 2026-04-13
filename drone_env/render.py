"""Pygame renderer for DroneNav2DEnv. Supports 'human' and 'rgb_array' modes."""
import numpy as np

PX_PER_M = 100
BG = (245, 245, 245)
BOUND_COLOR = (30, 30, 30)
OBSTACLE_COLOR = (120, 120, 120)
GOAL_COLOR = (40, 170, 60)
DRONE_COLOR = (40, 90, 200)
LIDAR_COLOR = (220, 40, 40)


class PygameRenderer:
    def __init__(self, world, render_mode: str):
        import pygame
        self._pygame = pygame
        self.world = world
        self.render_mode = render_mode
        self.w_px = int(world.width * PX_PER_M)
        self.h_px = int(world.height * PX_PER_M)

        pygame.init()
        if render_mode == "human":
            pygame.display.init()
            pygame.display.set_caption("DroneNav2D")
            self.surface = pygame.display.set_mode((self.w_px, self.h_px))
            self.clock = pygame.time.Clock()
        else:  # rgb_array
            self.surface = pygame.Surface((self.w_px, self.h_px))
            self.clock = None

    def _m_to_px(self, xy: np.ndarray):
        # Flip y so world y grows upward on screen.
        x = int((xy[0] - self.world.xmin) * PX_PER_M)
        y = int(self.h_px - (xy[1] - self.world.ymin) * PX_PER_M)
        return (x, y)

    def draw(self, pos, goal, lidar, angles):
        pg = self._pygame
        self.surface.fill(BG)

        # Bounds (thin rect).
        pg.draw.rect(self.surface, BOUND_COLOR, self.surface.get_rect(), 2)

        # Obstacles.
        for obs in self.world.obstacles:
            pg.draw.circle(self.surface, OBSTACLE_COLOR,
                           self._m_to_px(np.array([obs.x, obs.y])),
                           int(obs.r * PX_PER_M))

        # Goal.
        pg.draw.circle(self.surface, GOAL_COLOR,
                       self._m_to_px(goal),
                       int(self.world.goal_radius * PX_PER_M), 0)

        # Lidar beams (red lines from drone out to hit point).
        for t, theta in zip(lidar, angles):
            hit = pos + t * np.array([np.cos(theta), np.sin(theta)])
            pg.draw.line(self.surface, LIDAR_COLOR,
                         self._m_to_px(pos), self._m_to_px(hit), 1)
            pg.draw.circle(self.surface, LIDAR_COLOR, self._m_to_px(hit), 3)

        # Drone.
        pg.draw.circle(self.surface, DRONE_COLOR,
                       self._m_to_px(pos),
                       int(self.world.drone_radius * PX_PER_M))

        if self.render_mode == "human":
            pg.event.pump()
            pg.display.flip()
            self.clock.tick(30)
            return None
        else:
            arr = pg.surfarray.array3d(self.surface)
            return np.transpose(arr, (1, 0, 2))

    def close(self):
        pg = self._pygame
        if self.render_mode == "human":
            pg.display.quit()
        pg.quit()
