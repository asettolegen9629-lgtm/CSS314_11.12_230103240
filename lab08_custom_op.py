"""
Lab 3.1: Custom MPI Reduction Operator (Top-K Distributed Merge)
Run: mpirun --oversubscribe -np 6 python3 lab08_custom_op.py
"""

import os
import socket
import getpass
import hashlib
import numpy as np
from mpi4py import MPI

K = 12

def get_seed():
    raw = f"{getpass.getuser()}@{socket.gethostname()}".encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)

def top_k_merge_func(invec, inoutvec, datatype):
    arr_a = np.frombuffer(invec, dtype=np.float64)
    arr_b = np.frombuffer(inoutvec, dtype=np.float64)

    merged = np.unique(np.concatenate((arr_a, arr_b)))
    top_k = merged[::-1][:K]

    if len(top_k) < K:
        top_k = np.pad(top_k, (0, K - len(top_k)), constant_values=-np.inf)

    arr_b[:] = top_k

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    seed = get_seed()

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | Size: {size}")
    print(f"Rank {rank} PID: {os.getpid()}")

    rng = np.random.default_rng(seed + rank * 7919)
    local_data = rng.random(50_000, dtype=np.float64)

    local_top = np.unique(local_data)[::-1][:K]
    if len(local_top) < K:
        local_top = np.pad(local_top, (0, K - len(local_top)), constant_values=-np.inf)
    local_top = np.ascontiguousarray(local_top, dtype=np.float64)

    global_top = np.empty(K, dtype=np.float64)

    custom_op = MPI.Op.Create(top_k_merge_func, commute=True)
    comm.Reduce([local_top, MPI.DOUBLE], [global_top, MPI.DOUBLE], op=custom_op, root=0)
    custom_op.Free()

    all_data = comm.gather(local_data, root=0)
    if rank == 0:
        central_all = np.concatenate(all_data)
        expected_top = np.unique(central_all)[::-1][:K]
        assert np.array_equal(global_top, expected_top), "Custom MPI.Op Top-12 mismatch!"
        print("\n[VERIFIED] Distributed Top-12 matches central sort of 300,000 elements:")
        for idx, val in enumerate(global_top, 1):
            print(f"  #{idx:<2}: {val:.12f}")

if __name__ == "__main__":
    main()
