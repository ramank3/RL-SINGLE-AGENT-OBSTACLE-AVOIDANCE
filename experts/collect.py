"""Collect expert demonstration trajectories.

Usage:
    PYTHONPATH=. python -m experts.collect --expert reactive_pf --target-success 100

Writes three files under --out (default: expert_data/):
    <name>.npz                       — successes, imitation.data.serialize format
    <name>_failures.debug.npz        — failures, plain np.savez (NOT BC-loadable)
    <name>_meta.json                 — counts, seeds, termination breakdown, timestamp

The failure file uses a deliberately different schema so that
`imitation.data.serialize.load()` will fail on it rather than silently loading
collision/timeout episodes as training trajectories.
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np

from experts.common import make_env, run_episode, episode_to_trajectory


EXPERT_MODULES = {
    "reactive_pf": ("experts.reactive_pf", "ReactivePF"),
}


def load_expert(name: str):
    if name not in EXPERT_MODULES:
        raise SystemExit(f"Unknown expert '{name}'. Known: {list(EXPERT_MODULES)}")
    mod_name, cls_name = EXPERT_MODULES[name]
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    # Experts may or may not use world — common.py protocol allows None.
    env = make_env()
    world = env.unwrapped._world
    env.close()
    return cls(world=world)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", required=True, choices=list(EXPERT_MODULES))
    ap.add_argument("--target-success", type=int, default=100,
                    help="Stop after this many successful episodes.")
    ap.add_argument("--max-attempts", type=int, default=None,
                    help="Upper bound on seeds tried (default: target-success * 5).")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("expert_data"))
    args = ap.parse_args()

    if args.max_attempts is None:
        args.max_attempts = args.target_success * 5

    args.out.mkdir(parents=True, exist_ok=True)
    expert = load_expert(args.expert)
    env = make_env()

    successes = []          # list[Trajectory]
    success_seeds = []
    success_goals = []      # for per-goal breakdown

    fail_obs_chunks = []    # list of (T+1, 8) arrays
    fail_act_chunks = []    # list of (T, 2) arrays
    fail_starts = [0]       # episode_starts index (over obs)
    fail_reasons = []
    fail_seeds = []

    termination_counts = {"goal": 0, "collision": 0, "timeout": 0, "unknown": 0}

    t0 = time.time()
    seed = args.seed_start
    attempts = 0
    while len(successes) < args.target_success and attempts < args.max_attempts:
        ep = run_episode(env, expert, seed=seed)
        termination_counts[ep.termination] = termination_counts.get(ep.termination, 0) + 1

        if ep.success:
            successes.append(episode_to_trajectory(ep))
            success_seeds.append(seed)
            success_goals.append(ep.goal.tolist())
        else:
            fail_obs_chunks.append(ep.obs)
            fail_act_chunks.append(ep.acts)
            fail_starts.append(fail_starts[-1] + ep.obs.shape[0])
            fail_reasons.append(ep.termination)
            fail_seeds.append(seed)

        seed += 1
        attempts += 1

    wallclock = time.time() - t0
    env.close()

    # ------- write successes (imitation format) -------
    from imitation.data import serialize
    succ_path = args.out / f"{args.expert}.npz"
    serialize.save(succ_path, successes)

    # ------- write failures (deliberately incompatible format) -------
    fail_path = args.out / f"{args.expert}_failures.debug.npz"
    if fail_obs_chunks:
        fail_obs = np.concatenate(fail_obs_chunks, axis=0).astype(np.float32)
        fail_acts = np.concatenate(fail_act_chunks, axis=0).astype(np.float32)
    else:
        fail_obs = np.zeros((0, 8), dtype=np.float32)
        fail_acts = np.zeros((0, 2), dtype=np.float32)
    np.savez(
        fail_path,
        obs=fail_obs,
        acts=fail_acts,
        episode_starts=np.asarray(fail_starts, dtype=np.int64),
        termination_reason=np.asarray(fail_reasons, dtype=object),
        seeds=np.asarray(fail_seeds, dtype=np.int64),
    )

    # ------- per-goal success breakdown -------
    goal_counts = {}
    for g in success_goals:
        k = f"{g[0]:.2f},{g[1]:.2f}"
        goal_counts[k] = goal_counts.get(k, 0) + 1

    meta = {
        "expert": args.expert,
        "n_success": len(successes),
        "n_failure": len(fail_reasons),
        "target_success": args.target_success,
        "max_attempts": args.max_attempts,
        "attempts_used": attempts,
        "seed_start": args.seed_start,
        "seed_end_exclusive": seed,
        "success_seeds": success_seeds,
        "per_goal_success_counts": goal_counts,
        "termination_counts": termination_counts,
        "wallclock_sec": round(wallclock, 3),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    meta_path = args.out / f"{args.expert}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # ------- console summary -------
    print(f"[collect] expert={args.expert} attempts={attempts} "
          f"success={len(successes)}/{args.target_success} "
          f"fail={len(fail_reasons)} wallclock={wallclock:.1f}s")
    print(f"[collect] terminations: {termination_counts}")
    print(f"[collect] wrote {succ_path}")
    print(f"[collect] wrote {fail_path}")
    print(f"[collect] wrote {meta_path}")
    if len(successes) < args.target_success:
        print(f"[collect] WARNING: target {args.target_success} not reached "
              f"(max_attempts={args.max_attempts}).")


if __name__ == "__main__":
    main()
