"""
Lab 2.2: Uneven Scatterv / Gatherv Displacement Corruption

Three Structural Bugs Identified:
1. Element Loss: `counts = [L // size] * size` truncates the remainder `L % size`, leaving 
   trailing elements of `global_arr` completely un-scattered and un-gathered.
2. Buffer Sizing Error: `local_buf` was allocated with a uniform size `L // size` on all ranks, 
   whereas the lowest `L % size` ranks require `L // size + 1` elements.
3. Displacement & Type/Layout Assumptions: `displs` used uniform `i * (L // size)` strides instead 
   of the exclusive prefix sum of `counts`, and `global_arr`/`out_arr` must be explicitly typed 
   as contiguous `np.float64` arrays to match `MPI.DOUBLE`.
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

def compute_counts_displs(total_len, size):
    base, rem = divmod(total_len, size)
    counts = [base + (1 if i < rem else 0) for i in range(size)]
    displs = [sum(counts[:i]) for i in range(size)]
    return counts, displs

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    seed = get_seed()

    L = 1000 + (seed % 313)

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | P={size}, L={L}")
    print(f"Rank {rank} PID: {os.getpid()}")

    counts, displs = compute_counts_displs(L, size)
    local_count = counts[rank]

    if rank == 0:
        rng = np.random.default_rng(seed)
        global_arr = rng.random(L, dtype=np.float64)
        out_arr = np.empty(L, dtype=np.float64)
    else:
        global_arr = None
        out_arr = None

    local_buf = np.empty(local_count, dtype=np.float64)

    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
    local_buf = np.sin(local_buf) + rank
    comm.Gatherv(local_buf, [out_arr, counts, displs, MPI.DOUBLE], root=0)

    if rank == 0:
        ref_arr = np.empty(L, dtype=np.float64)
        for r in range(size):
            start = displs[r]
            end = start + counts[r]
            ref_arr[start:end] = np.sin(global_arr[start:end]) + r

        assert np.array_equal(out_arr, ref_arr), "Mismatch with serial reference!"
        print(f"[VERIFIED] P={size}: Exact element-wise equality confirmed (max diff = {np.max(np.abs(out_arr - ref_arr))}).\n")

if __name__ == "__main__":
    main()
