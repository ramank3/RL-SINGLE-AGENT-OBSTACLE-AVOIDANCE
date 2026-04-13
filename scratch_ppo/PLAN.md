# scratch_ppo — Parallel PPO-from-Scratch Baseline

> **Handoff doc for a fresh Claude Code chat.** Before reading further, read `../PROJECT_PLAN.md` top to bottom — this file assumes that context. Also read `HANDOFF.md` in this directory for the chat-specific decisions behind choices made here.

---

## 1. What this is and why

A **parallel tangent** to the main BC→PPO pipeline described in `PROJECT_PLAN.md`. The scientific question: **does the BC warm-start (main plan Steps 3-5) actually help, or does PPO-from-scratch solve `DroneNav2D-v0` on its own?**

Quantitative anchor: the scripted `reactive_pf` expert measured `success_rate = 0.68` on this env. If PPO-from-scratch reaches `≥ 0.70`, BC warm-start is unnecessary for this task; if it falls short, BC warm-start's contribution becomes precisely the gap we'd measure in Step 5.

**Scope guarantee:** nothing in `drone_env/`, `experts/`, `tests/`, `scripts/`, `models/`, or `../PROJECT_PLAN.md` is modified. `rm -rf scratch_ppo/` fully removes this experiment.

---

## 2. Current state — live checklist (update in-place as phases complete)

| Phase | Status | Notes |
|---|---|---|
| Code scaffolded on laptop | ✅ | config.py, train.py, launch.py, eval.py, reward_wrappers.py |
| requirements.txt pinned + pushed | ✅ | Python 3.12, torch cu124, SB3 2.2.1 |
| Plumbing smoke test on laptop | ⏭ | `python -m scratch_ppo.train --config smoke --seed 0` |
| Repo pushed to GitHub | ⏭ | `git push -u origin main` from laptop |
| Repo pulled on server | ⏭ | server-Claude responsibility |
| Server venv from requirements.txt | ⏭ | server-Claude responsibility |
| Server-side pytest 8/8 | ⏭ | `PYTHONPATH= pytest tests/test_env.py -v` |
| Server-side plumbing smoke test | ⏭ | same command as above |
| Parallel CPU+CUDA full run (500k × 2) | ⏭ | `python -m scratch_ppo.launch --matrix device_compare --gpus 1` |
| Eval + device decision recorded | ⏭ | both `eval.json` + wallclock in HANDOFF.md |
| Matrix (3 seeds, chosen device) | ⏭ | only if full run healthy |
| Results committed + pushed | ⏭ | config/eval/summary/PNG + results.md |
| Laptop cross-check on pull | ⏭ | human validates committed artifacts |

---

## 3. Invariants

- **Task + env:** `DroneNav2D-v0` as defined in `../PROJECT_PLAN.md §3`. **Do NOT modify** any file in `drone_env/`.
- **Success threshold:** `eval_success_rate ≥ 0.70` (anchored to `reactive_pf` measured 0.68).
- **Reward mode:** `dense` for the primary runs. `sparse` is a future variant.
- **Policy architecture:** SB3 `MlpPolicy` defaults (tanh activations, [64, 64] hidden).
- **Observation normalization:** OFF (env already emits `Box(-1, 1)` by construction).
- **Reward normalization:** ON (`VecNormalize(norm_reward=True)`).
- **Vectorization:** `SubprocVecEnv` with `n_envs=16` per run.
- **Default device:** CPU (provisional — see §5 + `HANDOFF.md`).
- **Seed convention:** training seeds 0, 1, 2 for the matrix; eval seed_base 100_000+ to keep eval episodes distinct from training-time rollouts.

---

## 4. File layout

```
scratch_ppo/
├── __init__.py
├── config.py              # PPOConfig dataclass + PRESETS ({"default", "smoke"})
├── train.py               # single-run entry: `python -m scratch_ppo.train ...`
├── eval.py                # post-hoc deterministic eval (writes eval.json)
├── launch.py              # matrix launcher (device_compare, small)
├── reward_wrappers.py     # empty stub; populated only if user approves
├── PLAN.md                # this file
├── HANDOFF.md             # chat-specific decisions
├── results.md             # auto-generated table (written after matrix runs)
└── runs/                  # one subdir per run (mostly gitignored; see §8)
    └── <run_id>/
        ├── config.json        ← committed
        ├── eval.json          ← committed
        ├── summary.json       ← committed
        ├── learning_curve.png ← committed
        ├── tb/                ← gitignored
        ├── checkpoints/       ← gitignored
        ├── final_model.zip    ← gitignored
        └── vec_normalize.pkl  ← gitignored
```

`run_id` format: `{config_name}_seed{seed}_{device}` (e.g. `default_seed0_cpu`, `smoke_seed0_cpu`).

---

## 5. Device choice is empirical

**Prior expectation:** PPO on this tiny MLP (8-dim obs, SB3 default architecture [64, 64], few thousand params) may be CPU-bound rather than GPU-bound, because CUDA launch overhead can dominate the tiny compute cost for networks this small. **This is a provisional hypothesis, not a verified fact.** See `HANDOFF.md` for the measured decision and rationale after step 2 of verification.

---

## 6. Verification sequence

Three-step sequence answering orthogonal questions (see §7):

### 6.1 — Plumbing smoke test (~2 min, any device)

```bash
python -m scratch_ppo.train --config smoke --seed 0
```

Passes if: no exceptions, `scratch_ppo/runs/smoke_seed0_cpu/final_model.zip` exists, `config.json`+`eval.json`+`summary.json`+`learning_curve.png` all written, `tb/` has event files.

**What this validates:** env → VecEnv → PPO → callbacks → save pipeline works.
**What this does NOT validate:** convergence, reward shaping, or policy quality — those are answered in step 6.2.

### 6.2 — Parallel CPU + CUDA full runs (~15-20 min wallclock)

Launch two 500k-step runs concurrently, same seed, one on CPU one on CUDA:

```bash
# CUDA run pinned to GPU 1 (GPU 0 is in use by another user per diagnostics)
python -m scratch_ppo.launch --matrix device_compare --gpus 1
```

This answers three orthogonal questions in one compute batch:

**(a) Device comparison** — record wallclock from both `summary.json` files. Decision:
- One device >15% faster → use it going forward
- Within ~5% → default to CPU for operational simplicity
- Record decision + numbers in `HANDOFF.md §Device decision`

**(b) Reward validation** — inspect curve shape in `learning_curve.png` or TB:
- `rollout/ep_rew_mean` trending upward
- `rollout/ep_len_mean` decreasing (faster goal-reaching) or diverging to 200 (timeout)
- `train/entropy_loss` evolving smoothly, not collapsing to 0
- `train/value_loss` decreasing
- CPU and CUDA curves should track each other closely — bonus cross-device determinism check

**(c) Baseline conclusion** — after runs, run `eval.py` on each (see 6.3). Compare `success_rate` to the 0.70 threshold. Interpretation regimes in §8 and `HANDOFF.md`.

**Early-abort safety net:** watch TB during first ~30k steps. If either curve shows obvious pathology (flat reward, entropy collapsed, value loss exploding), kill both runs and diagnose before burning the remaining wallclock.

### 6.3 — Post-hoc deterministic eval

```bash
python -m scratch_ppo.eval --run scratch_ppo/runs/default_seed0_cpu --n-episodes 100
python -m scratch_ppo.eval --run scratch_ppo/runs/default_seed0_cuda --n-episodes 100
```

Writes `eval.json` per run with full schema: success_rate, collision_rate, timeout_rate, episode length stats, reward stats, path length, min clearance, per-goal breakdown.

### 6.4 — Matrix (only if 6.2 curves are healthy)

```bash
python -m scratch_ppo.launch --matrix small --device <chosen>
```

3 seeds × default config on the chosen device. Gives mean ± std of `eval_success_rate` — the real baseline number.

Then regenerate `results.md` (a simple aggregation of `summary.json` + `eval.json` across all runs).

---

## 7. Three different questions — don't conflate them

| Question | How answered | Threshold-based? | Actor on failure |
|---|---|---|---|
| **Pipeline validation** — "does code run?" | Smoke test (6.1) | Binary (pass/fail) | Agent halts + debugs |
| **Reward validation** — "does PPO learn from this reward?" | Curve shape (6.2b) | No — shape-based | Agent early-aborts + reports |
| **Baseline conclusion** — "does PPO-from-scratch beat reactive_pf?" | eval_success_rate vs 0.70 (6.2c) | Yes — ≥0.70 target | **User decides** next move |

A run can pass reward validation AND fall short of baseline conclusion. That's coherent, not a contradiction. Do not merge them.

---

## 8. When this tangent ends

**Primary rule:** after one full-run batch + optional 3-seed matrix, return to `../PROJECT_PLAN.md §2` Step 3 — **regardless of outcome**. This tangent does NOT iterate on configs. The 0.70 threshold labels the result; it does not gate further iteration. See `HANDOFF.md` for the three labeling regimes (≥0.70, 0.50–0.70, <0.50).

Record: `eval_success_rate` mean ± std across seeds, device decision, wallclock, any notable findings. Return to main plan.

---

## 9. Hard rules for the agent (read this before touching anything)

1. **Do NOT modify any file in `drone_env/`, `experts/`, `tests/`, `scripts/`, `models/`, or `../PROJECT_PLAN.md`.** Everything for this tangent lives inside `scratch_ppo/`.
2. **Do NOT change SB3 hyperparameters in `config.py` without explicit user approval.** SB3 defaults are intentional. See `HANDOFF.md §Debugging heuristics` for the diagnostic order that comes BEFORE hyperparameter tuning.
3. **Do NOT add reward shaping by editing `drone_env/env.py`.** If reward tuning is needed (and the user approves), add a `gym.RewardWrapper` subclass in `reward_wrappers.py` and set `reward_wrapper="<ClassName>"` in a new preset in `config.py`.
4. **Commit policy — never commit the gitignored bulk.** `tb/`, `checkpoints/`, `final_model.zip`, `vec_normalize.pkl` are intentionally gitignored. Commit only: `config.json`, `eval.json`, `summary.json`, `learning_curve.png`, and the aggregated `scratch_ppo/results.md`.
5. **Report, don't fix.** When training fails, the agent's job is diagnose + report to the user. Fixes that touch reward shaping or hyperparameters require explicit approval.

---

## 10. Kickoff (for a fresh Claude session on the server)

```
1. Read ../PROJECT_PLAN.md top to bottom.
2. Read scratch_ppo/PLAN.md (this file) and scratch_ppo/HANDOFF.md.
3. Create venv:   python -m venv venv && source venv/bin/activate
4. Install:       pip install -r requirements.txt
5. Verify env:    PYTHONPATH= pytest tests/test_env.py -v     → expect 8/8
6. Smoke test:    python -m scratch_ppo.train --config smoke --seed 0
7. Report smoke test output, then WAIT for user confirmation before launching the full run batch.
```
