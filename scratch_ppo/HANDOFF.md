# scratch_ppo — Handoff Notes

Decisions made during the design chat (before any code was written) that aren't obvious from reading the code alone. Short-lived — once the experiment concludes, this file can be archived.

---

## Why a sibling folder (not under `experts/` or `models/`)

`experts/` is reserved in `PROJECT_PLAN.md §5` for BC data-collection experts (scripted policies, A*, teleop, etc.) — semantically a different thing from trained RL policies. `models/` is reserved in `PROJECT_PLAN.md §4` for BC→PPO pipeline artifacts (e.g., `bc_<expert>.zip`). Putting `ppo_scratch_seed0.zip` in `models/` would confuse future readers about which model came from which pipeline. Sibling folder = clean namespace + follows the repo's "deletable experiments" convention (`PROJECT_PLAN.md §8`).

---

## Why `VecNormalize(norm_reward=True, norm_obs=False)`

**Obs normalization off:** the env already emits observations pre-normalized to `Box(-1, 1)` by construction (`drone_env/env.py:130-139`), so `norm_obs=True` would be redundant double-normalization.

**Reward normalization on:** our dense reward is bimodal — per-step shaping ≈ 0.1 (progress) − 0.01 (time penalty), while terminal bonuses are ±10. That's a ~100× scale gap. Without running-std reward scaling, the value function's MSE loss is dominated by terminal events (loss ~100 for a terminal miss vs ~0.01 for a per-step miss), so the network learns to predict terminals and essentially ignores fine-grained state quality. Fine-grained `V(s)` is exactly what PPO's advantage estimator needs to provide per-action policy gradient signal — without it, policy updates become noisy and unstable.

**Decision asymmetry (why "on" is the safe default):**
- On + actually needed → training works.
- On + not strictly needed → training works, trivial overhead.
- Off + needed → training fails or oscillates for hours before diagnosis.
- Off + not needed → training works.

3/4 paths lead to "works" and the one failure mode is expensive. For a baseline experiment where we want to remove scale-related variables from the debugging search space, default on.

**Alternatives we rejected and why:**
- Hard reward clipping (e.g. clip to ±1): cruder, loses information between "barely collided" and "solidly collided."
- Lower terminal magnitudes in `drone_env/env.py`: would work but modifies main-project scope, which is forbidden by this tangent's invariants.
- Lower learning rate to compensate: couples hyperparams to reward scale, which is exactly the coupling VecNormalize is designed to break.

**How to flip it off if ever needed:** add a new preset in `config.py` with `normalize_reward=False` — no code edit required.

---

## Why the smoke test validates plumbing only

Training can fail three different ways:

1. Pipeline broken (code crashes)
2. Reward function poorly shaped for PPO exploration (training doesn't converge)
3. Hyperparameters wrong (training plateaus or diverges)

A smoke test at "does 5k steps run without exception?" eliminates #1 only — making a later flat learning curve unambiguously #2 or #3. Sharpening the failure space upfront is cheaper than guessing at diagnosis time.

---

## Why we run CPU + CUDA in parallel (not sequentially, not just one)

Three questions get answered by a single 15-20 minute compute batch:

- **Device comparison:** which wallclock is faster?
- **Reward validation:** are the curves shaped healthily?
- **Baseline conclusion:** does `eval_success_rate` reach 0.70?

Plus a bonus **cross-device determinism sanity check**: CPU and CUDA runs with the same seed should produce closely-tracking curves. Large divergence = nondeterministic kernel, broken seed propagation, or numerical issue — something worth catching before trusting any matrix results.

Cost of running both in parallel: zero extra wallclock (server has idle GPUs and idle cores).

Cost of running only one: we'd either guess the device choice (risking a slower baseline) or run a separate device-comparison test (costing extra time).

---

## Device decision (filled in after step 6.2 of verification)

| Metric | CPU | CUDA |
|---|---|---|
| Wallclock (s) | **TBD** | **TBD** |
| Steps/sec | **TBD** | **TBD** |
| Final eval_success_rate | **TBD** | **TBD** |
| Max abs deviation of `ep_rew_mean` curves | **TBD** | — |

**Chosen device for matrix:** **TBD**
**Rationale:** **TBD**

---

## Debugging heuristics (if the full run is flat)

**Hard rule:** hyperparameters are a LAST resort. SB3 defaults are tuned for this class of task (MuJoCo-scale continuous control) and should plausibly work for an 8-dim obs / 2-dim action dense-reward task. Exhaust all other root causes first. **Any hyperparameter change requires explicit user approval — do not autonomously tune.**

When training is flat, check curves in this order:

1. `rollout/ep_len_mean` — **stuck at 200?** Agent is hitting TimeLimit, not reaching the goal. Likely exploration failure. **Investigate, don't tune yet.**
2. `train/entropy_loss` — **collapsed to ~0 early?** Policy has prematurely stopped exploring. **Note as finding, raise to user before considering `ent_coef` change.**
3. `rollout/ep_rew_mean` — **flat negative around -10 to -12?** Agent is colliding repeatedly. Collision penalty may be dominating. **This is a reward-shaping question. Reward shaping must NOT touch `drone_env/` — if needed, propose a `gym.RewardWrapper` in `reward_wrappers.py` to the user.**
4. `train/value_loss` — **diverging (growing)?** Returns too high-variance for the value function. **Note as finding, raise to user.**
5. **Compute budget** — has the run had enough steps? **Propose extending `total_timesteps` to 1M to user if other diagnostics are clean.**
6. *Only after 1-5 are exhausted AND user approves*: consider hyperparameter changes.

**Summary action rule for the agent:** when training fails, the agent's job is to *diagnose and report*, not to *fix*. Fixes that touch reward (via `reward_wrappers.py`) or SB3 hyperparameters require explicit user approval. This prevents silent scope creep into main-project territory and prevents blind hyperparameter sweeps that mask real issues.

---

## Stop condition — threshold labels the result, does NOT gate iteration

The 0.70 threshold is anchored to `reactive_pf`'s measured 0.68 (confirmed by user from actual evaluation — this is a real number, not a placeholder). **Its purpose is to label the tangent's outcome for the final writeup, NOT to decide whether to keep running configs.** This tangent runs one full-run batch + optional 3-seed matrix, then returns to main plan — regardless of whether the threshold is hit.

Three labeling regimes:

- **≥ 0.70** → "PPO-from-scratch matches/beats the `reactive_pf` scripted expert. BC warm-start appears unnecessary for this task."
- **0.50 – 0.70** → "PPO-from-scratch learns the task but falls short of the expert. BC warm-start's contribution in Step 5 is exactly this gap — useful intermediate result."
- **< 0.50** → "PPO-from-scratch fails to converge meaningfully within 500k steps under default configs. BC warm-start strongly motivated; investigating *why* (reward / exploration / compute) becomes a candidate follow-up, not part of this tangent."

Any attempt to "chase a better number" via reward-wrapper or hyperparameter changes requires explicit user approval and likely pushes the work outside this tangent's original scope.

---

## Workflow loop (laptop ↔ server via GitHub)

```
[laptop — design chat]                [server — VS Code Remote-SSH]
──────────────────────                ─────────────────────────────
1. Write scratch_ppo/ code
2. Write PLAN.md + HANDOFF.md
3. Write requirements.txt
4. Run local smoke test (sanity)
5. git commit + git push
                                 →    6. git pull
                                      7. Read PROJECT_PLAN.md + PLAN.md + HANDOFF.md
                                      8. Create venv from requirements.txt
                                      9. PYTHONPATH= pytest tests/test_env.py -v (8/8)
                                     10. Plumbing smoke test (~2 min)
                                     11. Parallel CPU+CUDA full run (~15-20 min)
                                     12. Validate: eval.json + curves
                                     13. Matrix (3 seeds on chosen device)
                                     14. Regenerate results.md
                                     15. Commit config/eval/summary/PNG/results.md
                                     16. git push
17. git pull                     ←
18. Cross-check: results.md, PNGs,
    JSON numbers, git SHA consistency
19. Return to PROJECT_PLAN.md Step 3
```

Validation happens on both sides: server-Claude verifies each run locally before committing (no point pushing garbage); the user cross-checks committed artifacts on the laptop after pull (no point trusting numbers blindly).

---

## What gets committed vs. gitignored

**Committed (small, authoritative, text-ish):**
- `scratch_ppo/runs/<run_id>/config.json`
- `scratch_ppo/runs/<run_id>/eval.json`
- `scratch_ppo/runs/<run_id>/summary.json`
- `scratch_ppo/runs/<run_id>/learning_curve.png`
- `scratch_ppo/results.md` (aggregated table)

**Gitignored (large, recomputable from seed + config):**
- `scratch_ppo/runs/<run_id>/tb/`
- `scratch_ppo/runs/<run_id>/checkpoints/`
- `scratch_ppo/runs/<run_id>/final_model.zip`
- `scratch_ppo/runs/<run_id>/vec_normalize.pkl`
- `scratch_ppo/runs/<run_id>/eval_log/`
- `scratch_ppo/runs/*.launch.log`

If anyone wants to play with a trained policy on a different machine, `scp` the `.zip` and `.pkl` over manually — don't commit them.

---

## Server prerequisite status (checked during design chat)

- Python 3.12.9 + venv ✅
- 5× RTX 6000 Ada (48 GB each), driver 565.77, CUDA 12.7 runtime / 12.6 toolkit ✅ (GPU 0 busy, GPUs 1-4 free)
- Disk: 944 GB free ✅
- PyPI reachable ✅
- Git 2.43.0 ✅ — `user.name` / `user.email` must be set before first server-side commit
- Claude Code extension present at `~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude` (VS Code Remote-SSH setup) ✅
- Repo on GitHub (transport decided: GitHub push/pull)
