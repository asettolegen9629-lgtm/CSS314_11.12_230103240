import hashlib
import json
import os
import resource
import time
from typing import Any, Dict, List, Optional


def get_machine_user() -> str:
    try:
        return os.getlogin()
    except OSError:
        return os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())


def worker_seed_hex(worker_id: int) -> str:
    node = os.uname().nodename
    user = get_machine_user()
    raw = f"{node}: {user}:{worker_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def snapshot_rusage(who: int = resource.RUSAGE_SELF) -> Dict[str, Any]:
    ru = resource.getrusage(who)
    return {
        "ru_utime": ru.ru_utime,
        "ru_stime": ru.ru_stime,
        "ru_maxrss": ru.ru_maxrss,
        "ru_nvcsw": ru.ru_nvcsw,
        "ru_nivcsw": ru.ru_nivcsw,
    }


def delta_rusage(start: Dict[str, Any], end: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ru_utime_delta": round(end["ru_utime"] - start["ru_utime"], 6),
        "ru_stime_delta": round(end["ru_stime"] - start["ru_stime"], 6),
        "ru_maxrss_kb": max(start["ru_maxrss"], end["ru_maxrss"]),
        "ru_nvcsw_delta": end["ru_nvcsw"] - start["ru_nvcsw"],
        "ru_nivcsw_delta": end["ru_nivcsw"] - start["ru_nivcsw"],
    }


def compute_gustafson_metrics(
    p: int,
    t_p: float,
    t1_base: float,
    t_setup: float,
    t_reduce: float,
    alpha_mode: str = "reduce_over_tp",
) -> Dict[str, float]:
    t_p_safe = max(t_p, 1e-9)
    if alpha_mode == "setup_plus_reduce":
        alpha_p = (t_setup + t_reduce) / t_p_safe
    else:
        alpha_p = t_reduce / t_p_safe
    alpha_p = max(0.0, min(1.0, alpha_p))
    e_weak = t1_base / t_p_safe
    s_scaled = p - alpha_p * (p - 1)
    return {
        "alpha_p": alpha_p,
        "E_weak": e_weak,
        "S_scaled": s_scaled,
    }


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")