import ctypes
import hashlib
import json
import os
import sys
from typing import Any, Dict

if sys.platform != "win32":
    import resource as _posix_resource
else:
    _posix_resource = None


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _filetime_to_sec(ft: _FILETIME) -> float:
    val = (ft.dwHighDateTime << 32) | ft.dwLowDateTime
    return val / 1e7


def get_machine_user() -> str:
    try:
        return os.getlogin()
    except OSError:
        return (
            os.environ.get("USERNAME")
            or os.environ.get("USER")
            or os.environ.get("LOGNAME")
            or (str(os.getuid()) if hasattr(os, "getuid") else "user")
        )


def worker_seed_hex(worker_id: int) -> str:
    node = os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "win-node")
    user = get_machine_user()
    raw = f"{node}: {user}:{worker_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def snapshot_rusage(who: int = 0) -> Dict[str, Any]:
    if _posix_resource is not None:
        ru = _posix_resource.getrusage(who)
        return {
            "ru_utime": ru.ru_utime,
            "ru_stime": ru.ru_stime,
            "ru_maxrss": ru.ru_maxrss,
            "ru_nvcsw": ru.ru_nvcsw,
            "ru_nivcsw": ru.ru_nivcsw,
        }

    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    h_proc = kernel32.GetCurrentProcess()

    c_time = _FILETIME()
    e_time = _FILETIME()
    k_time = _FILETIME()
    u_time = _FILETIME()
    kernel32.GetProcessTimes(
        h_proc,
        ctypes.byref(c_time),
        ctypes.byref(e_time),
        ctypes.byref(k_time),
        ctypes.byref(u_time),
    )

    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    peak_rss_kb = 0
    if psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
        peak_rss_kb = int(pmc.PeakWorkingSetSize // 1024)

    return {
        "ru_utime": _filetime_to_sec(u_time),
        "ru_stime": _filetime_to_sec(k_time),
        "ru_maxrss": peak_rss_kb,
        "ru_nvcsw": 0,
        "ru_nivcsw": 0,
    }


def delta_rusage(start: Dict[str, Any], end: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ru_utime_delta": round(max(0.0, end["ru_utime"] - start["ru_utime"]), 6),
        "ru_stime_delta": round(max(0.0, end["ru_stime"] - start["ru_stime"]), 6),
        "ru_maxrss_kb": max(start["ru_maxrss"], end["ru_maxrss"]),
        "ru_nvcsw_delta": max(0, end["ru_nvcsw"] - start["ru_nvcsw"]),
        "ru_nivcsw_delta": max(0, end["ru_nivcsw"] - start["ru_nivcsw"]),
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