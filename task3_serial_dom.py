import hashlib
import multiprocessing as mp
import os
import time
from typing import Dict, List, Tuple

from telemetry import (
    append_jsonl,
    compute_gustafson_metrics,
    delta_rusage,
    snapshot_rusage,
    worker_seed_hex,
)

WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 2
LOG_PATH = "logs/task3.jsonl"


def _merge_sort_tuples(items: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    n = len(items)
    if n <= 1:
        return items
    mid = n // 2
    left = _merge_sort_tuples(items[:mid])
    right = _merge_sort_tuples(items[mid:])
    merged: List[Tuple[int, int, str]] = []
    i = j = 0
    ln, rn = len(left), len(right)
    while i < ln and j < rn:
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    if i < ln:
        merged.extend(left[i:])
    if j < rn:
        merged.extend(right[j:])
    return merged


def _extract_worker(args: Tuple[int, int, int]) -> Tuple[int, List[Tuple[int, int, str]]]:
    worker_id, k1, trial_idx = args
    pid = os.getpid()
    base_seed = f"{worker_seed_hex(worker_id)}:serial_dom:{trial_idx}".encode("utf-8")
    candidates: List[Tuple[int, int, str]] = []

    for idx in range(k1):
        h = hashlib.sha256(base_seed + idx.to_bytes(4, "little")).digest()
        val = int.from_bytes(h[:8], "little")
        # Локальная фильтрация кандидатов
        if (val & 0x7) == 0:
            bucket = (val >> 8) & 0x3FF
            tag = h[8:12].hex()
            # Дополнительный локальный хеш-раунд
            chk = int.from_bytes(hashlib.sha256(h).digest()[:4], "little")
            candidates.append((bucket, chk ^ (idx & 0xFFFF), tag))

    return pid, candidates


def run_serial_dom_trial(p: int, k1: int, trial_idx: int) -> Dict:
    parent_pid = os.getpid()
    ru_start = snapshot_rusage()
    t0_ns = time.perf_counter_ns()

    t_setup_start = time.perf_counter_ns()
    tasks = [(wid, k1, trial_idx) for wid in range(p)]
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=p) as pool:
        worker_outputs = pool.map(_extract_worker, tasks, chunksize=1)
    t_par_end = time.perf_counter_ns()

    # Последовательная глобальная агрегация в родительском процессе
    t_red_start = time.perf_counter_ns()
    worker_pids = [w[0] for w in worker_outputs]
    all_items: List[Tuple[int, int, str]] = []
    for _, cand_list in worker_outputs:
        all_items.extend(cand_list)

    # Дедупликация + кросс-корреляция соседних элементов
    seen = set()
    deduped: List[Tuple[int, int, str]] = []
    for item in all_items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)

    correlated: List[Tuple[int, int, str]] = []
    for i, item in enumerate(deduped):
        prev_chk = deduped[i - 1][1] if i > 0 else 0xA5A5A5A5
        corr_val = ((item[1] * 2654435761) ^ prev_chk) & 0xFFFFFFFF
        correlated.append((item[0], corr_val, item[2]))

    sorted_items = _merge_sort_tuples(correlated)
    h_final = hashlib.sha256()
    for bkt, cval, tag in sorted_items:
        h_final.update(bkt.to_bytes(4, "little"))
        h_final.update(cval.to_bytes(4, "little"))
        h_final.update(tag.encode("ascii"))
    digest = h_final.hexdigest()
    t_red_end = time.perf_counter_ns()

    t1_ns = time.perf_counter_ns()
    ru_end = snapshot_rusage()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_parallel = (t_par_end - t_par_start) / 1e9
    t_reduce = (t_red_end - t_red_start) / 1e9
    t_p = (t1_ns - t0_ns) / 1e9

    return {
        "task": "task3_serial_dom",
        "p": p,
        "trial": trial_idx,
        "K1_per_worker": k1,
        "W_units": p * k1,
        "aggregated_count": len(sorted_items),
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


def calibrate_k1() -> Tuple[int, float]:
    target = 150.0
    k1 = 800_000
    while True:
        rec = run_serial_dom_trial(p=1, k1=k1, trial_idx=-1)
        dt = rec["T_p"]
        print(f"[calib task3] K1={k1} -> T1={dt:.2f}s (target ~{target}s)")
        if 135.0 <= dt <= 165.0:
            return k1, dt
        ratio = max(0.35, min(3.0, target / max(dt, 0.05)))
        k1 = max(50_000, int(round(k1 * ratio)))


def main() -> None:
    k1, t1_ref = calibrate_k1()
    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            rec = run_serial_dom_trial(p=p, k1=k1, trial_idx=trial)
            metrics = compute_gustafson_metrics(
                p=p,
                t_p=rec["T_p"],
                t1_base=t1_ref,
                t_setup=rec["T_setup"],
                t_reduce=rec["T_reduce"],
                alpha_mode="setup_plus_reduce",
            )
            rec["W_over_W1"] = float(p)
            rec.update(metrics)
            append_jsonl(LOG_PATH, rec)
            print(
                f"[task3] p={p} trial={trial} T_p={rec['T_p']:.2f}s "
                f"T_reduce={rec['T_reduce']:.2f}s alpha={rec['alpha_p']:.4f} S_scaled={rec['S_scaled']:.4f}"
            )


if __name__ == "__main__":
    main()