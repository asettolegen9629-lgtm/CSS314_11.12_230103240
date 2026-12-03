import json
import os
import sys
from typing import Any, Dict, List

LOG_FILES = [
    "logs/task1.jsonl",
    "logs/task2.jsonl",
    "logs/task3.jsonl",
    "logs/task4.jsonl",
]
MIN_CUMULATIVE_SECONDS = 5700.0
REQUIRED_RUSAGE_KEYS = {
    "ru_utime_delta",
    "ru_stime_delta",
    "ru_maxrss_kb",
    "ru_nvcsw_delta",
    "ru_nivcsw_delta",
}


def load_records(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        raise RuntimeError(f"Missing log file: {path}")
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            for req in ("task", "p", "T_p", "T_setup", "T_parallel", "T_reduce", "state_sha256", "rusage"):
                if req not in rec:
                    raise RuntimeError(f"Missing key '{req}' in {path}:{line_no}")
            if not REQUIRED_RUSAGE_KEYS.issubset(rec["rusage"].keys()):
                raise RuntimeError(f"Incomplete rusage fields in {path}:{line_no}")
            records.append(rec)
    if not records:
        raise RuntimeError(f"No records found in {path}")
    return records


def verify_task4_hashes(task4_recs: List[Dict[str, Any]]) -> None:
    by_key: Dict[tuple, Dict[str, str]] = {}
    for rec in task4_recs:
        key = (rec["p"], rec.get("trial", 1), rec.get("N_particles"))
        mode = rec.get("mode", "unknown")
        by_key.setdefault(key, {})[mode] = rec["state_sha256"]

    for key, modes in by_key.items():
        ipc_h = modes.get("ipc_pool_map")
        shm_h = modes.get("shared_memory_barrier")
        if not ipc_h or not shm_h:
            raise RuntimeError(f"Missing IPC or SHM record for Task 4 key={key}")
        if ipc_h != shm_h:
            raise RuntimeError(f"Hash mismatch for Task 4 key={key}: IPC={ipc_h} vs SHM={shm_h}")


def main() -> None:
    all_records: List[Dict[str, Any]] = []
    for lf in LOG_FILES:
        recs = load_records(lf)
        all_records.extend(recs)

    task4_recs = [r for r in all_records if r["task"] == "task4_nbody_weak"]
    verify_task4_hashes(task4_recs)

    total_time = sum(float(r["T_p"]) for r in all_records)
    print(f"Records validated: {len(all_records)}")
    print(f"Task 4 IPC vs SharedMemory SHA-256 check: PASSED")
    print(f"Cumulative recorded T_p: {total_time:.2f}s (required >= {MIN_CUMULATIVE_SECONDS:.2f}s)")
    if total_time < MIN_CUMULATIVE_SECONDS:
        print(
            f"WARNING: Cumulative runtime {total_time:.2f}s is below {MIN_CUMULATIVE_SECONDS:.2f}s.",
            file=sys.stderr,
        )

    print()
    header = (
        f"{'Task':<18} | {'Mode':<21} | {'p':>2} | {'W(p)/W1':>8} | "
        f"{'T_p (s)':>9} | {'alpha_p':>8} | {'E_weak':>8} | {'S_scaled':>8}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    for r in all_records:
        mode = r.get("mode", "-")
        w_ratio = float(r.get("W_over_W1", r["p"]))
        t_p = float(r["T_p"])
        alpha_p = float(r.get("alpha_p", 0.0))
        e_weak = float(r.get("E_weak", 0.0))
        s_scaled = float(r.get("S_scaled", 0.0))
        print(
            f"{r['task']:<18} | {mode:<21} | {int(r['p']):>2} | {w_ratio:>8.2f} | "
            f"{t_p:>9.2f} | {alpha_p:>8.4f} | {e_weak:>8.4f} | {s_scaled:>8.4f}"
        )


if __name__ == "__main__":
    main()