"""Arrow-key manual control of the drone. Sanity-check dynamics, lidar, collision, goal."""
import numpy as np
import pygame
import gymnasium as gym
import drone_env  # noqa: F401


def main():
    env = gym.make("DroneNav2D-v0", render_mode="human")
    obs, info = env.reset(seed=0)
    env.render()

    running = True
    clock = pygame.time.Clock()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                env.reset()

        keys = pygame.key.get_pressed()
        vx = (1.0 if keys[pygame.K_RIGHT] else 0.0) - (1.0 if keys[pygame.K_LEFT] else 0.0)
        vy = (1.0 if keys[pygame.K_UP] else 0.0) - (1.0 if keys[pygame.K_DOWN] else 0.0)
        action = np.array([vx, vy], dtype=np.float32)

        obs, r, term, trunc, info = env.step(action)
        env.render()
        print(f"r={r:+.3f}  dist={info.get('dist_to_goal', 0):.2f}  "
              f"lidar={np.round(info['lidar'], 2).tolist()}  "
              f"{'GOAL' if info.get('goal_reached') else ''}"
              f"{'COLLISION' if info.get('collision') else ''}",
              end="\r")
        if term or trunc:
            print()
            env.reset()

        clock.tick(30)

    env.close()


if __name__ == "__main__":
    main()
