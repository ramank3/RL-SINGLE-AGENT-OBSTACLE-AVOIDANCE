"""Random-policy rollout. Prints mean reward, mean episode length, termination-cause counts."""
import numpy as np
import gymnasium as gym
import drone_env  # noqa: F401  (registers env)

N_EPISODES = 20


def main():
    env = gym.make("DroneNav2D-v0")
    returns, lengths = [], []
    n_goal = n_collision = n_timeout = 0

    for ep in range(N_EPISODES):
        obs, info = env.reset(seed=ep)
        ep_return, steps = 0.0, 0
        while True:
            a = env.action_space.sample()
            obs, r, term, trunc, info = env.step(a)
            ep_return += r
            steps += 1
            if term or trunc:
                if term and info.get("goal_reached"):
                    n_goal += 1
                elif term and info.get("collision"):
                    n_collision += 1
                else:
                    n_timeout += 1
                break
        returns.append(ep_return)
        lengths.append(steps)

    env.close()
    print(f"Episodes:       {N_EPISODES}")
    print(f"Mean return:    {np.mean(returns):+.3f}")
    print(f"Mean length:    {np.mean(lengths):.1f} steps")
    print(f"Goal reached:   {n_goal}")
    print(f"Collision:      {n_collision}")
    print(f"Timeout:        {n_timeout}")


if __name__ == "__main__":
    main()
