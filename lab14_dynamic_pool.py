"""
Lab 4.4: Master-Worker Dynamic Task Pool with Poison-Pill Termination
Run: mpirun --oversubscribe -np 6 python3 lab14_dynamic_pool.py
"""

import os
import math
import socket
import getpass
import hashlib
from mpi4py import MPI

TAG_WORK = 1
TAG_STOP = 2

def get_seed():
    raw = f"{getpass.getuser()}@{socket.gethostname()}".encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)

def smallest_factor_or_prime(n):
    if n < 2:
        return n
    if n % 2 == 0:
        return 2
    limit = math.isqrt(n)
    d = 3
    while d <= limit:
        if n % d == 0:
            return d
        d += 2
    return n

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    seed = get_seed()

    assert size >= 2, "Requires at least 2 MPI ranks (1 master + >=1 worker)."

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | Workers: {size - 1}")
    print(f"Rank {rank} PID: {os.getpid()}")

    num_tasks = 64
    base_n = 10**12 + (seed % 10**6)

    if rank == 0:
        tasks = [(t, base_n + t * 9973) for t in range(num_tasks)]

        t_ser_start = MPI.Wtime()
        serial_results = {t: smallest_factor_or_prime(n) for t, n in tasks}
        serial_time = MPI.Wtime() - t_ser_start

        t_par_start = MPI.Wtime()
        next_task_idx = 0
        active_workers = 0
        parallel_results = {}

        worker_tasks_count = {w: 0 for w in range(1, size)}
        worker_busy_time = {w: 0.0 for w in range(1, size)}

        for w in range(1, size):
            if next_task_idx < num_tasks:
                comm.send(tasks[next_task_idx], dest=w, tag=TAG_WORK)
                next_task_idx += 1
                active_workers += 1
            else:
                comm.send(None, dest=w, tag=TAG_STOP)

        while active_workers > 0:
            status = MPI.Status()
            t_id, factor, elapsed = comm.recv(source=MPI.ANY_SOURCE, tag=TAG_WORK, status=status)
            src = status.Get_source()

            parallel_results[t_id] = factor
            worker_tasks_count[src] += 1
            worker_busy_time[src] += elapsed

            if next_task_idx < num_tasks:
                comm.send(tasks[next_task_idx], dest=src, tag=TAG_WORK)
                next_task_idx += 1
            else:
                comm.send(None, dest=src, tag=TAG_STOP)
                active_workers -= 1

        parallel_time = MPI.Wtime() - t_par_start

        assert parallel_results == serial_results, "Mismatch between parallel and serial results!"

        print("\n--- Worker Load-Balance Summary ---")
        print(f"{'Worker Rank':<12} | {'Tasks Done':<12} | {'Busy CPU Time (s)'}")
        print("-" * 46)
        for w in range(1, size):
            print(f"{w:<12} | {worker_tasks_count[w]:<12} | {worker_busy_time[w]:.4f}")

        print("-" * 46)
        print(f"Serial Baseline Time  : {serial_time:.4f} s")
        print(f"Parallel Wall Time    : {parallel_time:.4f} s")
        print(f"Parallel Speedup      : {serial_time / parallel_time:.2f}x")
    else:
        while True:
            status = MPI.Status()
            task = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
            if status.Get_tag() == TAG_STOP:
                break
            t_id, n_val = task
            t0 = MPI.Wtime()
            res = smallest_factor_or_prime(n_val)
            dt = MPI.Wtime() - t0
            comm.send((t_id, res, dt), dest=0, tag=TAG_WORK)

if __name__ == "__main__":
    main()
