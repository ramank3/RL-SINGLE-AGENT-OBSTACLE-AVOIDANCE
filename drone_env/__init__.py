"""DroneNav2D gymnasium environment."""
import gymnasium

gymnasium.register(
    id="DroneNav2D-v0",
    entry_point="drone_env.env:DroneNav2DEnv",
    max_episode_steps=200,
)
