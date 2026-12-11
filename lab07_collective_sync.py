"""
Lab 2.3: Collective Divergence & Conditional Barrier Deadlock
Run: mpirun --oversubscribe -np 4 python3 lab07_collective_sync.py
"""

import os
import socket
import getpass
import hashlib
import numpy as np
from mpi4py import MPI

def get_seed():
    raw = f"{getpass.getuser()}@{socket.gethostname()}".encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    seed = get_seed()

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | Size: {size}")
    print(f"Rank {rank} PID: {os.getpid()}")

    first_exit_it = None
    for it in range(1, 500):
        res = abs(np.sin(seed + rank * it))
        if res < 0.05:
            first_exit_it = it
            break

    all_exits = comm.gather((rank, first_exit_it), root=0)
    if rank == 0:
        valid_exits = [(r, it) for r, it in all_exits if it is not None]
        earliest = min(valid_exits, key=lambda x: x[1])
        print(f"\n[FORENSICS] Individual exit iterations: {all_exits}")
        print(f"[FORENSICS] Deadlock occurs at iteration {earliest[1]} when Rank {earliest[0]} "
              f"breaks early while remaining ranks block inside comm.allreduce().")

    converged_it = None
    final_global_res = None

    for it in range(1, 500):
        res = float(abs(np.sin(seed + rank * it)))
        global_max = comm.allreduce(res, op=MPI.MAX)
        if global_max < 0.05:
            converged_it = it
            final_global_res = global_max
            break

    if rank == 0:
        if converged_it is not None:
            print(f"[SYNCHRONIZED] Global convergence reached at iteration {converged_it} "
                  f"with global max residual = {final_global_res:.6f}")
        else:
            print("[SYNCHRONIZED] Reached max iterations (499) synchronously without global residual < 0.05.")

if __name__ == "__main__":
    main()
