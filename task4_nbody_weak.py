import array
import hashlib
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import random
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
STEPS = 25
DT = 0.005
SOFTENING2 = 1e-4
LOG_PATH = "logs/task4.jsonl"


def _init_particles(n_particles: int, seed_str: str) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[float], List[float]]:
    seed_int = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed_int)
    x = [rng.uniform(-1.0, 1.0) for _ in range(n_particles)]
    y = [rng.uniform(-1.0, 1.0) for _ in range(n_particles)]
    z = [rng.uniform(-1.0, 1.0) for _ in range(n_particles)]
    vx = [rng.uniform(-0.1, 0.1) for _ in range(n_particles)]
    vy = [rng.uniform(-0.1, 0.1) for _ in range(n_particles)]
    vz = [rng.uniform(-0.1, 0.1) for _ in range(n_particles)]
    m = [rng.uniform(0.5, 2.0) for _ in range(n_particles)]
    return x, y, z, vx, vy, vz, m


def _hash_state(x: List[float], y: List[float], z: List[float], vx: List[float], vy: List[float], vz: List[float]) -> str:
    h = hashlib.sha256()
    for arr in (x, y, z, vx, vy, vz):
        for v in arr:
            h.update(f"{v:.12e}".encode("ascii"))
    return h.hexdigest()


def _ipc_force_slice(args: Tuple[int, int, List[float], List[float], List[float], List[float]]) -> Tuple[int, int, int, List[float], List[float], List[float]]:
    start, end, x, y, z, m = args
    pid = os.getpid()
    n = len(x)
    ax_s = [0.0] * (end - start)
    ay_s = [0.0] * (end - start)
    az_s = [0.0] * (end - start)

    for idx in range(start, end):
        xi, yi, zi = x[idx], y[idx], z[idx]
        ax = ay = az = 0.0
        for j in range(n):
            if j == idx:
                continue
            dx = x[j] - xi
            dy = y[j] - yi
            dz = z[j] - zi
            d2 = dx * dx + dy * dy + dz * dz + SOFTENING2
            inv_d3 = m[j] / (d2 * math.sqrt(d2))
            ax += dx * inv_d3
            ay += dy * inv_d3
            az += dz * inv_d3
        ax_s[idx - start] = ax
        ay_s[idx - start] = ay
        az_s[idx - start] = az

    return pid, start, end, ax_s, ay_s, az_s


def run_nbody_ipc(p: int, n_particles: int, trial_idx: int) -> Dict:
    parent_pid = os.getpid()
    ru_start = snapshot_rusage()
    t0_ns = time.perf_counter_ns()

    t_setup_start = time.perf_counter_ns()
    x, y, z, vx, vy, vz, m = _init_particles(n_particles, f"{worker_seed_hex(0)}:nbody:{n_particles}")
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=p)
    ranges: List[Tuple[int, int]] = []
    base = n_particles // p
    rem = n_particles % p
    cur = 0
    for wid in range(p):
        cnt = base + (1 if wid < rem else 0)
        ranges.append((cur, cur + cnt))
        cur += cnt
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    worker_pids_set = set()
    for _ in range(STEPS):
        payload = [(s, e, x, y, z, m) for (s, e) in ranges]
        res = pool.map(_ipc_force_slice, payload, chunksize=1)
        for w_pid, s, e, ax_s, ay_s, az_s in res:
            worker_pids_set.add(w_pid)
            for k in range(e - s):
                idx = s + k
                vx[idx] += ax_s[k] * DT
                vy[idx] += ay_s[k] * DT
                vz[idx] += az_s[k] * DT
                x[idx] += vx[idx] * DT
                y[idx] += vy[idx] * DT
                z[idx] += vz[idx] * DT
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    pool.close()
    pool.join()
    digest = _hash_state(x, y, z, vx, vy, vz)
    t_red_end = time.perf_counter_ns()

    t1_ns = time.perf_counter_ns()
    ru_end = snapshot_rusage()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_parallel = (t_par_end - t_par_start) / 1e9
    t_reduce = (t_red_end - t_red_start) / 1e9
    t_p = (t1_ns - t0_ns) / 1e9

    return {
        "task": "task4_nbody_weak",
        "mode": "ipc_pool_map",
        "p": p,
        "trial": trial_idx,
        "N_particles": n_particles,
        "W_units": p * (n_particles ** 2),
        "parent_pid": parent_pid,
        "worker_pids": sorted(worker_pids_set),
        "wall_start_ns": t0_ns,
        "wall_end_ns": t1_ns,
        "T_p": t_p,
        "T_setup": t_setup,
        "T_parallel": t_parallel,
        "T_reduce": t_reduce,
        "rusage": delta_rusage(ru_start, ru_end),
        "state_sha256": digest,
    }


# --- SharedMemory + Barrier worker ---
_SHM_NAME = ""
_SHM_N = 0
_SHM_BARRIER = None
_SHM_Q = None


def _shm_worker_init(shm_name: str, n_particles: int, barrier: mp.Barrier, out_q: mp.Queue) -> None:
    global _SHM_NAME, _SHM_N, _SHM_BARRIER, _SHM_Q
    _SHM_NAME = shm_name
    _SHM_N = n_particles
    _SHM_BARRIER = barrier
    _SHM_Q = out_q


def _shm_worker_loop(args: Tuple[int, int, int]) -> Tuple[int, List[float], List[float], List[float], List[float], List[float], List[float]]:
    wid, start, end = args
    pid = os.getpid()
    shm = shared_memory.SharedMemory(name=_SHM_NAME, create=False)
    buf = shm.buf
    n = _SHM_N

    # Раскладка в буфере: x[n], y[n], z[n], m[n] (float64 = 8 байт каждое)
    off_x = 0
    off_y = n * 8
    off_z = n * 16
    off_m = n * 24

    arr_x = array.array("d")
    arr_y = array.array("d")
    arr_z = array.array("d")
    arr_m = array.array("d")
    arr_m.frombytes(buf[off_m : off_m + n * 8])

    vx_s = [0.0] * (end - start)
    vy_s = [0.0] * (end - start)
    vz_s = [0.0] * (end - start)
    x_s = [0.0] * (end - start)
    y_s = [0.0] * (end - start)
    z_s = [0.0] * (end - start)

    # Начальные скорости и координаты из shm
    arr_x.frombytes(buf[off_x : off_x + n * 8])
    arr_y.frombytes(buf[off_y : off_y + n * 8])
    arr_z.frombytes(buf[off_z : off_z + n * 8])
    for k in range(end - start):
        x_s[k] = arr_x[start + k]
        y_s[k] = arr_y[start + k]
        z_s[k] = arr_z[start + k]

    for step in range(STEPS):
        _SHM_BARRIER.wait()
        arr_x = array.array("d")
        arr_y = array.array("d")
        arr_z = array.array("d")
        arr_x.frombytes(buf[off_x : off_x + n * 8])
        arr_y.frombytes(buf[off_y : off_y + n * 8])
        arr_z.frombytes(buf[off_z : off_z + n * 8])

        for k in range(end - start):
            idx = start + k
            xi, yi, zi = x_s[k], y_s[k], z_s[k]
            ax = ay = az = 0.0
            for j in range(n):
                if j == idx:
                    continue
                dx = arr_x[j] - xi
                dy = arr_y[j] - yi
                dz = arr_z[j] - zi
                d2 = dx * dx + dy * dy + dz * dz + SOFTENING2
                inv_d3 = arr_m[j] / (d2 * math.sqrt(d2))
                ax += dx * inv_d3
                ay += dy * inv_d3
                az += dz * inv_d3
            vx_s[k] += ax * DT
            vy_s[k] += ay * DT
            vz_s[k] += az * DT
            x_s[k] = xi + vx_s[k] * DT
            y_s[k] = yi + vy_s[k] * DT
            z_s[k] = zi + vz_s[k] * DT

        # Записываем свой срез координат обратно в SharedMemory
        slice_bytes = array.array("d", x_s).tobytes()
        buf[off_x + start * 8 : off_x + end * 8] = slice_bytes
        buf[off_y + start * 8 : off_y + end * 8] = array.array("d", y_s).tobytes()
        buf[off_z + start * 8 : off_z + end * 8] = array.array("d", z_s).tobytes()
        _SHM_BARRIER.wait()

    buf.release()
    shm.close()
    return pid, x_s, y_s, z_s, vx_s, vy_s, vz_s


def run_nbody_shm(p: int, n_particles: int, trial_idx: int) -> Dict:
    parent_pid = os.getpid()
    ru_start = snapshot_rusage()
    t0_ns = time.perf_counter_ns()

    t_setup_start = time.perf_counter_ns()
    x, y, z, vx, vy, vz, m = _init_particles(n_particles, f"{worker_seed_hex(0)}:nbody:{n_particles}")
    nbytes = n_particles * 4 * 8
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    shm.buf[0 : n_particles * 8] = array.array("d", x).tobytes()
    shm.buf[n_particles * 8 : n_particles * 16] = array.array("d", y).tobytes()
    shm.buf[n_particles * 16 : n_particles * 24] = array.array("d", z).tobytes()
    shm.buf[n_particles * 24 : n_particles * 32] = array.array("d", m).tobytes()

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(p)
    out_q = ctx.Queue()
    pool = ctx.Pool(
        processes=p,
        initializer=_shm_worker_init,
        initargs=(shm.name, n_particles, barrier, out_q),
    )

    ranges: List[Tuple[int, int, int]] = []
    base = n_particles // p
    rem = n_particles % p
    cur = 0
    for wid in range(p):
        cnt = base + (1 if wid < rem else 0)
        ranges.append((wid, cur, cur + cnt))
        cur += cnt
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    results = pool.map(_shm_worker_loop, ranges, chunksize=1)
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    pool.close()
    pool.join()
    x_f = [0.0] * n_particles
    y_f = [0.0] * n_particles
    z_f = [0.0] * n_particles
    vx_f = [0.0] * n_particles
    vy_f = [0.0] * n_particles
    vz_f = [0.0] * n_particles
    worker_pids = []
    for wid, (w_pid, xs, ys, zs, vxs, vys, vzs) in enumerate(results):
        worker_pids.append(w_pid)
        _, s, e = ranges[wid]
        x_f[s:e] = xs
        y_f[s:e] = ys
        z_f[s:e] = zs
        vx_f[s:e] = vxs
        vy_f[s:e] = vys
        vz_f[s:e] = vzs
    digest = _hash_state(x_f, y_f, z_f, vx_f, vy_f, vz_f)
    shm.buf.release()
    shm.close()
    shm.unlink()
    t_red_end = time.perf_counter_ns()

    t1_ns = time.perf_counter_ns()
    ru_end = snapshot_rusage()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_parallel = (t_par_end - t_par_start) / 1e9
    t_reduce = (t_red_end - t_red_start) / 1e9
    t_p = (t1_ns - t0_ns) / 1e9

    return {
        "task": "task4_nbody_weak",
        "mode": "shared_memory_barrier",
        "p": p,
        "trial": trial_idx,
        "N_particles": n_particles,
        "W_units": p * (n_particles ** 2),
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
    target = 160.0
    n1 = 420
    while True:
        rec = run_nbody_ipc(p=1, n_particles=n1, trial_idx=-1)
        dt = rec["T_p"]
        print(f"[calib task4] N1={n1} (25 steps) -> T1={dt:.2f}s (target ~{target}s)")
        if 145.0 <= dt <= 175.0:
            return n1, dt
        # Время растёт примерно как N^2
        ratio = max(0.5, min(2.0, math.sqrt(target / max(dt, 0.05))))
        n1 = max(50, int(round(n1 * ratio)))


def main() -> None:
    n1, t1_ref = calibrate_n1()
    for p in WORKERS_LIST:
        n_p = int(round(math.sqrt(p) * n1))
        for trial in range(1, 2):
            rec_ipc = run_nbody_ipc(p=p, n_particles=n_p, trial_idx=trial)
            m_ipc = compute_gustafson_metrics(
                p=p,
                t_p=rec_ipc["T_p"],
                t1_base=t1_ref,
                t_setup=rec_ipc["T_setup"],
                t_reduce=rec_ipc["T_reduce"],
                alpha_mode="setup_plus_reduce",
            )
            rec_ipc["N1"] = n1
            rec_ipc["W_over_W1"] = float(p)
            rec_ipc.update(m_ipc)
            append_jsonl(LOG_PATH, rec_ipc)

            rec_shm = run_nbody_shm(p=p, n_particles=n_p, trial_idx=trial)
            m_shm = compute_gustafson_metrics(
                p=p,
                t_p=rec_shm["T_p"],
                t1_base=t1_ref,
                t_setup=rec_shm["T_setup"],
                t_reduce=rec_shm["T_reduce"],
                alpha_mode="setup_plus_reduce",
            )
            rec_shm["N1"] = n1
            rec_shm["W_over_W1"] = float(p)
            rec_shm.update(m_shm)
            append_jsonl(LOG_PATH, rec_shm)

            same_hash = rec_ipc["state_sha256"] == rec_shm["state_sha256"]
            print(
                f"[task4] p={p} N={n_p} IPC={rec_ipc['T_p']:.2f}s SHM={rec_shm['T_p']:.2f}s "
                f"hash_match={same_hash}"
            )


if __name__ == "__main__":
    main()