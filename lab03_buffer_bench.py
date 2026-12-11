"""
Lab 1.3: Pickle Serialization Overhead vs. Direct Buffer Protocol

Memory-Layout Error Analysis:
The NumPy slice `M[:, ::2]` selects every second column of a 2D row-major (C-order) array.
In physical memory, the elements of this slice are strided rather than contiguous 
(C_CONTIGUOUS = False, strides = (32768, 16)). Uppercase methods in mpi4py (such as `comm.Bcast`) 
require an object exposing a single-segment contiguous Python buffer protocol so they can pass 
a raw C memory pointer (`void*`) directly to the underlying MPI library without intermediate copying.
Passing a non-contiguous slice directly raises `ValueError: ndarray is not C-contiguous` 
(or `BufferError: memoryview: underlying buffer is not C-contiguous`). Wrapping the slice with 
`np.ascontiguousarray(M[:, ::2])` materializes a contiguous memory block, resolving the error.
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
    comm.Barrier()

    shape = (4096, 4096)
    if rank == 0:
        rng = np.random.default_rng(seed)
        mat_a = rng.random(shape, dtype=np.float64)
    else:
        mat_a = None

    warmup, iters = 2, 15
    for _ in range(warmup):
        _ = comm.bcast(mat_a, root=0)

    comm.Barrier()
    t0 = MPI.Wtime()
    for _ in range(iters):
        _ = comm.bcast(mat_a, root=0)
    comm.Barrier()
    t_pickle = (MPI.Wtime() - t0) / iters

    mat_b = mat_a.copy() if rank == 0 else np.empty(shape, dtype=np.float64)
    for _ in range(warmup):
        comm.Bcast(mat_b, root=0)

    comm.Barrier()
    t0 = MPI.Wtime()
    for _ in range(iters):
        comm.Bcast(mat_b, root=0)
    comm.Barrier()
    t_buffer = (MPI.Wtime() - t0) / iters

    if rank == 0:
        mb_size = mat_b.nbytes / (1024 ** 2)
        print(f"\n--- Benchmark Timing Table (Matrix {shape}, {mb_size:.2f} MB, avg over {iters} runs) ---")
        print(f"{'Method':<22} | {'Avg Time (ms)':<15} | {'Throughput (MB/s)'}")
        print("-" * 60)
        print(f"{'comm.bcast (Pickle)':<22} | {t_pickle * 1000:<15.3f} | {mb_size / t_pickle:.2f}")
        print(f"{'comm.Bcast (Buffer)':<22} | {t_buffer * 1000:<15.3f} | {mb_size / t_buffer:.2f}")
        print("-" * 60)
        print(f"Speedup (Bcast vs bcast): {t_pickle / t_buffer:.2f}x")

    slice_shape = (4096, 2048)
    non_contig = mat_b[:, ::2] if rank == 0 else np.empty(slice_shape, dtype=np.float64)

    if rank == 0:
        print(f"\nTesting non-contiguous slice M[:, ::2] (C_CONTIGUOUS={non_contig.flags['C_CONTIGUOUS']}):")
    try:
        comm.Bcast(non_contig, root=0)
    except (ValueError, BufferError) as e:
        if rank == 0:
            print(f"[CAUGHT EXPECTED ERROR] {type(e).__name__}: {e}")

    contig_slice = np.ascontiguousarray(mat_b[:, ::2]) if rank == 0 else np.empty(slice_shape, dtype=np.float64)
    comm.Bcast(contig_slice, root=0)
    assert np.array_equal(contig_slice, mat_b[:, ::2])
    if rank == 0:
        print("[FIXED] Broadcast with np.ascontiguousarray() succeeded and verified.")

if __name__ == "__main__":
    main()
