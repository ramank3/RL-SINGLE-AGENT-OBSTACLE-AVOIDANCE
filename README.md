# drone-rl-2d

A reinforcement learning project for a 2D holonomic drone navigating to a goal while avoiding obstacles. The drone uses 4 world-frame lidar-like range sensors for perception. Training proceeds in two stages: behavior cloning (BC) as a warm-start from expert demonstrations, followed by PPO fine-tuning. The simulation is pure Python (no ROS, no Gazebo, no PyBullet) for simplicity and portability.
