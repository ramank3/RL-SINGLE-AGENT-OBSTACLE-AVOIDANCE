# drone-rl-2d — Project Plan

> **Handoff doc.** Read top-to-bottom if you're a fresh Claude Code chat picking up this repo. Sections are ordered: what this is → what's done → invariants → per-phase scope → conventions.

---

## 1. What this project is

A 2D holonomic drone reinforcement-learning project. A custom gymnasium env (`DroneNav2D-v0`) simulates a top-down Crazyflie-scale drone navigating to a goal while avoiding obstacles, using 4 world-frame lidar-like range sensors. The training pipeline is **behavior cloning (BC) warm-start** (via HuggingFace `imitation`) **→ PPO fine-tune** (via Stable-Baselines3).

**Why 2D and pure Python:** sim-to-sim transfer to the user's [crazyswarm2](https://github.com/IMRCLab/crazyswarm2) Gazebo Crazyflie setup. Trained policies must run there without unit conversion gymnastics. That's why the env uses meters / m·s⁻¹ / Crazyflie-realistic dimensions, and why the observation/action spaces are normalized with constants the Gazebo-side wrapper can reuse.

**Why from scratch:** a repo-triage pass found no >50% fit on GitHub. Everything was either differential-drive, 3D, PyBullet/MuJoCo-backed, or on legacy `gym`. Writing ~500 LOC we fully understand was comparable effort with a cleaner result. References used: [gym-navigation](https://github.com/NickGeramanis/gym-navigation) (API shape) and [two-d-nav-gym](https://github.com/ZikangXiong/two-d-nav-gym) (holonomic kinematics).

---

## 2. Current state (live checklist — update when phases complete)

| Phase | Status | Notes |
|---|---|---|
| Step 1 — scaffolding (venv, installs, git init) | ✅ Done | See `requirements.txt` implicit via venv |
| Step 2a — env build (`drone_env/`) | ✅ Done | 8/8 tests passing via `pytest tests/test_env.py` |
| Step 2b — manual flight test | ✅ Done | User drove it, confirmed dynamics/lidar/collision feel right |
| Step 3 — expert data collection | ⏭ Next | `experts/` package to be built; see §5 below |
| Step 4 — BC training | ⏭ Pending | Uses `imitation` library on data from Step 3 |
| Step 5 — PPO fine-tune | ⏭ Pending | Uses SB3, warm-starts from BC policy |
| Step 6 — sim-to-sim transfer to crazyswarm2 Gazebo | ⏭ Pending | Port the normalization wrapper + policy |

---

## 3. Invariants (these do not change across chats / phases)

**Env spec (`DroneNav2D-v0`, registered in `drone_env/__init__.py`):**

- **Arena:** 6 m × 6 m, origin (0, 0), bounded.
- **Kinematics:** holonomic point-mass, integration `pos += action * DT`.
- **Constants (`drone_env/env.py`):** `V_MAX=1.0 m/s`, `DT=0.1 s`, `MAX_RANGE=3.0 m`, `LIDAR_ANGLES = [0, π/2, π, 3π/2]` (world frame).
- **Drone radius:** 0.15 m. **Goal radius:** 0.25 m.
- **Start:** (0.5, 0.5) with ±0.2 m jitter each `reset()`.
- **Goals:** 4 fixed positions `[(5.5, 5.5), (5.5, 0.5), (0.5, 5.5), (3.0, 5.5)]`, sampled uniformly each reset.
- **Obstacles:** 5 fixed circles (see `drone_env/world.py :: default_world()`).
- **Observation:** 8-dim `Box(-1, 1, float32)` = `[dx/(2W), dy/(2H), vx/V_MAX, vy/V_MAX, lidar_0..3/MAX_RANGE]`. All terms strictly interior to [-1, 1] by construction — no clipping needed.
- **Action:** 2-dim `Box(-V_MAX, V_MAX, float32)` — commanded `(vx, vy)` in world frame.
- **Termination:** `terminated = goal_reached OR collision`. Env does NOT set `truncated` — gymnasium's `TimeLimit` wrapper handles it via `max_episode_steps=200`.
- **Reward modes:** `"dense"` (default, potential-based shaping with `+10`/`-10` terminals, see env.py for params) or `"sparse"` (`+1`/`-1`/`0`).
- **Info dict every step:** `pos`, `goal`, `goal_idx` (after the tweak in Step 3 prerequisite), `lidar`, plus per-step flags.
- **World access:** `env.unwrapped._world` exposes `obstacles`, `goals`, `start`, `drone_radius`, `goal_radius`, `xmin/xmax/ymin/ymax`, `width`, `height`.

**Stack (installed in `venv/`):**
- gymnasium 0.29.1, stable-baselines3 2.2.1, imitation 1.0.1
- numpy 2.4.4, torch 2.x, pygame, matplotlib 3.10.8

**Activate the venv:** `cd ~/drone-rl-2d && source venv/bin/activate`.

---

## 4. File layout

```
~/drone-rl-2d/
├── PROJECT_PLAN.md         # this file — overall roadmap
├── README.md               # short project description
├── drone_env/              # the gymnasium env (Step 2 — done)
│   ├── __init__.py         # gymnasium.register()
│   ├── env.py              # DroneNav2DEnv
│   ├── world.py            # World dataclass + default_world() factory
│   ├── sensors.py          # ray-casting lidar
│   └── render.py           # pygame renderer
├── tests/
│   └── test_env.py         # 8 tests: check_env, bounds, seeds, reward sanity, goal uniformity
├── scripts/
│   ├── random_rollout.py   # random-policy sanity
│   └── manual_control.py   # arrow-key pygame drive (used for flight test)
├── experts/                # Step 3 deliverable — TO BUILD, see §5
├── expert_data/            # output folders per expert, gitignored
├── models/                 # Step 4/5 training artifacts, gitignored
└── venv/
```

---

## 5. Step 3 scope — expert data collection (next phase)

**Goal:** generate expert demonstrations for BC, with a framework that makes trying multiple expert types cheap (add/delete a file = add/delete an expert).

**Prerequisite env tweak** (3 lines in `drone_env/env.py`, do this first):

```python
# In reset(): after goal_idx = int(self.np_random.integers(...))
self._goal_idx = goal_idx

# In _get_info(): always include
info = {
    "pos": self._pos.copy(),
    "goal": self._goal.copy(),
    "goal_idx": self._goal_idx,   # NEW
    "lidar": self._last_lidar.copy(),
}
```

Then `PYTHONPATH= pytest tests/test_env.py -v` → still 8/8 pass.

**Deliverable file structure:**

```
experts/
├── __init__.py
├── common.py                  # make_env, Trajectory builder, save/load, seed helpers
├── collect.py                 # CLI: python -m experts.collect --expert <name> --episodes N
├── eval.py                    # CLI: python -m experts.eval --expert <name> (or --all)
└── scripted_greedy.py         # reference expert (v1)

expert_data/<name>/
├── trajectories.npz           # imitation.data.serialize format
├── meta.json                  # expert, n_episodes, seed_range, env_version, timestamp
└── eval.json                  # written by eval.py
```

**Expert interface contract (class-based):**

```python
class Expert:
    name: str                                 # class attr, matches filename
    def __init__(self, world): ...            # world = env.unwrapped._world
    def reset(self, obs, info): ...           # start of episode
    def act(self, obs, info) -> np.ndarray:   # shape (2,), clipped by collect.py
        ...
```

**Allowed:** read `world` and any info field, keep per-episode state. **Forbidden:** calling `env.step`, mutating `world`, keeping state across `reset()`.

**Data format:** `imitation.data.types.Trajectory` + `imitation.data.serialize.save_trajectories() / load()`. BC consumes directly — no schema coupling.

**Evaluation metrics (`eval.py`):** success_rate, collision_rate, timeout_rate, mean/std episode_length, mean/std total_reward, mean path_length (m), mean min_clearance (m), per-goal breakdown (4 rows), collection_wallclock_sec.

**Reference expert — `scripted_greedy`:** ~50 LOC. Unit vector toward goal scaled to `V_MAX`; if `min(lidar) < 0.6 m`, rotate ±90° toward the side with larger clearance (tangent sidestep), decay over 3 steps. Deliberately imperfect — expect success_rate ∈ [0.3, 0.7].

**Default:** `--episodes 100`, seed `0..99`. Same seeds across experts → fair comparison.

**Verification sequence:**
1. Env tweak smoke: pytest 8/8.
2. Smoke collect: `--episodes 5` → `trajectories.npz` + `meta.json` exist.
3. BC-loadable check: `imitation.data.serialize.load(...)` returns trajectories with shapes `(T+1, 8)` and `(T, 2)`.
4. Full collect: `--episodes 100`.
5. Eval: prints table, writes `eval.json`.
6. Determinism: re-run step 4 same seed → byte-identical output.

**Adding a new expert (4 steps):** copy `scripted_greedy.py` → `<new>.py`, rewrite `act()`, `python -m experts.collect --expert <new>`, `python -m experts.eval --all`.

**Deleting an experiment:** `rm experts/<name>.py expert_data/<name>/ -r`. Nothing else references it.

Candidate experts to try (roughly in order of expected BC utility): `a_star`, `potential_fields`, `rrt` / `rrt_star`, `teleop_record` (wraps `manual_control.py`).

---

## 6. Step 4 scope — BC training (sketch, design later)

Use `imitation.algorithms.bc.BC`. Load trajectories from `expert_data/<chosen_expert>/trajectories.npz`. Policy architecture: SB3 `MlpPolicy` default (auto-encodes 8-dim obs to features). Output: `models/bc_<expert>.zip` loadable by SB3's PPO in Step 5.

Key decisions TBD: batch size, epochs, learning rate, eval protocol against held-out seeds. Will get its own plan doc (`STEP4_PLAN.md` or similar) when the phase starts.

---

## 7. Step 5 scope — PPO fine-tune (sketch, design later)

`stable_baselines3.PPO("MlpPolicy", env)` initialized with the BC policy weights. Train further on the env directly. Compare to a baseline PPO-from-scratch to quantify the BC warm-start benefit. Will get its own plan doc when the phase starts.

---

## 8. Working conventions

- **Stop points between phases.** Don't execute phase N+1 code before phase N is verified.
- **Modular over clever.** Prefer simple, inspectable code over tight abstractions. This project is partly for learning the full stack.
- **Run commands from the project root** so `PYTHONPATH=.` makes `drone_env` / `experts` importable. The venv handles packages; `PYTHONPATH=.` handles local modules.
- **Deletable experiments.** Each expert is one file + one data folder. Removing both fully removes the experiment.
- **Fair comparisons use identical seeds.** When evaluating multiple experts, use the same seed range so they see identical goal/start sequences.

---

## 9. Shell hygiene

ROS is installed on this machine. The user previously had `/opt/ros/jazzy/setup.bash` sourced in `~/.bashrc`, which leaked `/opt/ros/jazzy/lib/python3.12/site-packages` into every venv's `sys.path` via `PYTHONPATH`. This broke pytest plugin autodiscovery (ROS plugins loaded → crashed on missing `lark`).

**Current state:** `.bashrc` now defines a `rosenv()` function instead of auto-sourcing. Fresh shells are clean. Do NOT call `rosenv` when working on drone-rl-2d — only call it when working on cs2_ws.

**If a tool still complains about ROS leakage** (e.g., you're in a shell that was started before the `.bashrc` change), prefix with `PYTHONPATH= ` to reset:

```bash
PYTHONPATH= pytest tests/test_env.py -v
PYTHONPATH=. python -m experts.collect --expert scripted_greedy
```

---

## 10. Known flags / open items

- **World scale (6×6 m) is a guess** at typical crazyswarm2 lab arena. Confirm against the actual Gazebo world before Step 6 (sim-to-sim transfer). One-line change in `drone_env/world.py` if different.
- **Lidar is world-frame, not body-frame.** Crazyflie Multi-Ranger Deck is body-frame. Since 2D holonomic has no yaw state, world == body here. `sensors.cast_rays()` takes angles as a parameter, so a future yaw-aware wrapper is a one-line change.
- **`master` branch, no commits yet.** Rename to `main` before first commit if you plan to push to GitHub.
- **Numpy 2.x + SB3 2.2.1** may emit deprecation warnings during training. Env is unaffected.
- **Obstacle layout and goals are fixed in v1.** Randomization is deferred until the pipeline is end-to-end working (staging discipline: validate the machinery, then harden the task).
