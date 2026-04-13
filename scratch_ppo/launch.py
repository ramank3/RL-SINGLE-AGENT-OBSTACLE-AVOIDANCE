"""Matrix launcher: spawn N scratch_ppo.train jobs in parallel.

Usage:
    python -m scratch_ppo.launch --matrix device_compare           # CPU + CUDA, same seed, 500k
    python -m scratch_ppo.launch --matrix small --device cpu       # 3 seeds × default config, CPU
    python -m scratch_ppo.launch --matrix small --device cuda --gpus 1,2,3

Keeps the scheduler intentionally minimal — subprocess.Popen + wait().
Each job is an independent `python -m scratch_ppo.train ...` invocation.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


# Each entry: (config_name, seed, device_override or None)
MATRICES: dict[str, List[Tuple[str, int, str | None]]] = {
    # Two full runs, CPU + CUDA, same seed — answers device comparison + reward validation
    # + baseline conclusion in one compute batch. See PLAN.md §6, step 2.
    "device_compare": [
        ("default", 0, "cpu"),
        ("default", 0, "cuda"),
    ],
    # 3 seeds × default config for seed-variance bars after the device choice is made.
    "small": [
        ("default", 0, None),
        ("default", 1, None),
        ("default", 2, None),
    ],
}


def run_one(cfg: str, seed: int, device: str, gpu_id: int | None) -> subprocess.Popen:
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        sys.executable, "-m", "scratch_ppo.train",
        "--config", cfg,
        "--seed", str(seed),
        "--device", device,
    ]
    log_path = Path(__file__).parent / "runs" / f"{cfg}_seed{seed}_{device}.launch.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w")
    print(f"[launch] {cfg} seed={seed} device={device} gpu={gpu_id} → {log_path}")
    return subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default="device_compare", choices=sorted(MATRICES))
    p.add_argument("--device", default="cpu",
                   help="default device when matrix entry leaves device unspecified")
    p.add_argument("--gpus", default="", help="comma-separated GPU ids for round-robin (CUDA only)")
    args = p.parse_args()

    jobs = MATRICES[args.matrix]
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]

    procs: list[tuple[tuple, subprocess.Popen]] = []
    for i, (cfg, seed, dev_override) in enumerate(jobs):
        device = dev_override or args.device
        gpu = gpus[i % len(gpus)] if (gpus and device == "cuda") else None
        procs.append(((cfg, seed, device), run_one(cfg, seed, device, gpu)))

    print(f"[launch] waiting on {len(procs)} jobs...")
    failures = []
    for job, proc in procs:
        rc = proc.wait()
        status = "OK" if rc == 0 else f"FAIL(rc={rc})"
        print(f"[launch] {job} → {status}")
        if rc != 0:
            failures.append(job)

    if failures:
        print(f"[launch] {len(failures)} failed: {failures}")
        sys.exit(1)
    print("[launch] all jobs done.")


if __name__ == "__main__":
    main()
