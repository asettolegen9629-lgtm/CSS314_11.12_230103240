import hashlib
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

from telemetry import (
    append_jsonl,
    compute_gustafson_metrics,
    delta_rusage,
    snapshot_rusage,
    worker_seed_hex,
)

WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 3
LOG_PATH = "logs/task1.jsonl"


def _mc_worker(args: Tuple[int, int, int]) -> Tuple[int, str, float]:
    worker_id, n_samples, step_seed_salt = args
    pid = os.getpid()
    seed_str = f"{worker_seed_hex(worker_id)}:{step_seed_salt}"
    seed_int = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed_int)

    # Чисто вычислительный путь-интеграл (квази-случайные / джиттерные траектории)
    acc = 0.0
    n_steps = 16
    dt = 1.0 / n_steps
    sqrt_dt = math.sqrt(dt)
    for i in range(n_samples):
        x = 0.5 + 0.001 * ((i & 1023) / 1024.0)
        path_sum = 0.0
        for _ in range(n_steps):
            z = rng.gauss(0.0, 1.0)
            x = x + 0.05 * x * dt + 0.2 * x * sqrt_dt * z
            if x < 1e-6:
                x = 1e-6
            path_sum += math.sin(x) * math.exp(-0.1 * x * x)
        acc += math.cos(path_sum * dt)

    return pid, f"{acc:.12f}", acc


def run_mc_batch(p: int, total_samples: int, trial_idx: int) -> Dict:
    parent_pid = os.getpid()
    ru_start = snapshot_rusage()
    t0_ns = time.perf_counter_ns()

    t_setup_start = time.perf_counter_ns()
    base_n = total_samples // p
    rem = total_samples % p
    tasks = [
        (wid, base_n + (1 if wid < rem else 0), trial_idx * 100 + p)
        for wid in range(p)
    ]
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    worker_pids: List[int] = []
    partial_sums: List[float] = []
    partial_sigs: List[str] = []

    with ProcessPoolExecutor(max_workers=p) as ex:
        for w_pid, sig, val in ex.map(_mc_worker, tasks, chunksize=1):
            worker_pids.append(w_pid)
            partial_sigs.append(sig)
            partial_sums.append(val)
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    total_integral = sum(partial_sums) / max(total_samples, 1)
    digest = hashlib.sha256(
        "|".join(partial_sigs + [f"{total_integral:.15f}"]).encode("utf-8")
    ).hexdigest()
    t_red_end = time.perf_counter_ns()

    t1_ns = time.perf_counter_ns()
    ru_end = snapshot_rusage()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_parallel = (t_par_end - t_par_start) / 1e9
    t_reduce = (t_red_end - t_red_start) / 1e9
    t_p = (t1_ns - t0_ns) / 1e9

    return {
        "task": "task1_mc",
        "p": p,
        "trial": trial_idx,
        "W_units": total_samples,
        "parent_pid": parent_pid,
        "worker_pids": worker_pids,
        "wall_start_ns": t0_ns,
        "wall_end_ns": t1_ns,
        "T_p": t_p,
        "T_setup": t_setup,
        "T_parallel": t_parallel,
        "T_reduce": t_reduce,
        "rusage": delta_rusage(ru_start, ru_end),
        "state_sha256": digest,
    }


def calibrate_n1() -> Tuple[int, float]:
    target_min, target_max = 180.0, 210.0
    target_mid = 195.0
    n1 = 250_000
    while True:
        rec = run_mc_batch(p=1, total_samples=n1, trial_idx=-1)
        dt = rec["T_p"]
        print(f"[calib task1] N1={n1} -> T1={dt:.2f}s (target [{target_min}, {target_max}]s)")
        if target_min <= dt <= target_max:
            return n1, dt
        ratio = target_mid / max(dt, 0.05)
        ratio = max(0.35, min(3.0, ratio))
        n1 = max(10_000, int(round(n1 * ratio)))


def main() -> None:
    n1, t1_ref = calibrate_n1()
    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            rec = run_mc_batch(p=p, total_samples=p * n1, trial_idx=trial)
            metrics = compute_gustafson_metrics(
                p=p,
                t_p=rec["T_p"],
                t1_base=t1_ref,
                t_setup=rec["T_setup"],
                t_reduce=rec["T_reduce"],
                alpha_mode="reduce_over_tp",
            )
            rec["N1"] = n1
            rec["W_over_W1"] = float(p)
            rec.update(metrics)
            append_jsonl(LOG_PATH, rec)
            print(
                f"[task1] p={p} trial={trial} T_p={rec['T_p']:.2f}s "
                f"alpha={rec['alpha_p']:.4f} E_weak={rec['E_weak']:.4f} S_scaled={rec['S_scaled']:.4f}"
            )


if __name__ == "__main__":
    main()