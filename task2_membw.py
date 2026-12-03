import array
import hashlib
import multiprocessing as mp
import os
import time
from typing import Dict, Tuple

from telemetry import (
    append_jsonl,
    compute_gustafson_metrics,
    delta_rusage,
    snapshot_rusage,
    worker_seed_hex,
)

WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 2
SWEEPS = 40
LOG_PATH = "logs/task2.jsonl"


def _membw_worker(args: Tuple[int, int, int]) -> Tuple[int, str]:
    worker_id, m_elems, trial_idx = args
    pid = os.getpid()
    seed_int = int(
        hashlib.sha256(f"{worker_seed_hex(worker_id)}:membw:{trial_idx}".encode()).hexdigest(),
        16,
    )
    buf = array(
        "Q",
        (((i * 11400714819323198485 + seed_int) & ((1 << 64) - 1)) for i in range(m_elems)),
    )
    mask = m_elems - 1 if (m_elems & (m_elems - 1)) == 0 else 0
    stride = 1315423911  # нечётный шаг для стресса кэша/DRAM

    state = seed_int & ((1 << 64) - 1)
    for sweep in range(SWEEPS):
        idx = (seed_int + sweep * 7919) % m_elems
        for _ in range(m_elems):
            val = buf[idx]
            mixed = ((val ^ state ^ (val >> 17)) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            buf[idx] = mixed
            state = ((state << 13) | (state >> 51)) ^ mixed
            if mask:
                idx = (idx + stride) & mask
            else:
                idx += stride
                if idx >= m_elems:
                    idx %= m_elems

    h = hashlib.sha256()
    step = max(1, m_elems // 4096)
    for i in range(0, m_elems, step):
        h.update(buf[i].to_bytes(8, "little"))
    h.update(state.to_bytes(8, "little"))
    return pid, h.hexdigest()


def run_membw_trial(p: int, m1: int, trial_idx: int) -> Dict:
    parent_pid = os.getpid()
    ru_start = snapshot_rusage()
    t0_ns = time.perf_counter_ns()

    t_setup_start = time.perf_counter_ns()
    payload = [(wid, m1, trial_idx) for wid in range(p)]
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=p) as pool:
        results = pool.map(_membw_worker, payload, chunksize=1)
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    worker_pids = [r[0] for r in results]
    digest = hashlib.sha256("|".join(r[1] for r in results).encode("utf-8")).hexdigest()
    t_red_end = time.perf_counter_ns()

    t1_ns = time.perf_counter_ns()
    ru_end = snapshot_rusage()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_parallel = (t_par_end - t_par_start) / 1e9
    t_reduce = (t_red_end - t_red_start) / 1e9
    t_p = (t1_ns - t0_ns) / 1e9

    return {
        "task": "task2_membw",
        "p": p,
        "trial": trial_idx,
        "M1_per_worker": m1,
        "W_units": p * m1,
        "total_allocated_bytes": p * m1 * 8,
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


def calibrate_m1() -> Tuple[int, float]:
    target = 150.0
    m1 = 12_000_000
    while True:
        rec = run_membw_trial(p=1, m1=m1, trial_idx=-1)
        dt = rec["T_p"]
        print(f"[calib task2] M1={m1} (~{m1*8/1e6:.1f} MB) -> T1={dt:.2f}s (target ~{target}s)")
        if 135.0 <= dt <= 165.0:
            return m1, dt
        ratio = max(0.35, min(3.0, target / max(dt, 0.05)))
        m1 = max(500_000, int(round(m1 * ratio)))


def main() -> None:
    m1, t1_ref = calibrate_m1()
    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            rec = run_membw_trial(p=p, m1=m1, trial_idx=trial)
            metrics = compute_gustafson_metrics(
                p=p,
                t_p=rec["T_p"],
                t1_base=t1_ref,
                t_setup=rec["T_setup"],
                t_reduce=rec["T_reduce"],
                alpha_mode="reduce_over_tp",
            )
            rec["W_over_W1"] = float(p)
            rec.update(metrics)
            append_jsonl(LOG_PATH, rec)
            print(
                f"[task2] p={p} trial={trial} T_p={rec['T_p']:.2f}s "
                f"maxrss={rec['rusage']['ru_maxrss_kb']}KB E_weak={rec['E_weak']:.4f}"
            )


if __name__ == "__main__":
    main()