"""
Lab 1.4: Non-Blocking Ring Shift with Latency Hiding
Run: mpirun --oversubscribe -np 8 python3 lab04_ring_overlap.py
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

def heavy_compute(mat, vec):
    res = mat @ vec
    return float(np.dot(res, vec))

def run_ring(comm, init_vec, mat, local_vec, overlap=True):
    rank = comm.Get_rank()
    size = comm.Get_size()
    left = (rank - 1) % size
    right = (rank + 1) % size

    curr_buf = init_vec.copy()
    recv_buf = np.empty_like(init_vec)
    compute_acc = 0.0

    comm.Barrier()
    t_start = MPI.Wtime()

    for _ in range(size):
        req_recv = comm.Irecv(recv_buf, source=left, tag=100)
        req_send = comm.Isend(curr_buf, dest=right, tag=100)

        if overlap:
            compute_acc += heavy_compute(mat, local_vec)
            MPI.Request.Waitall([req_recv, req_send])
        else:
            MPI.Request.Waitall([req_recv, req_send])
            compute_acc += heavy_compute(mat, local_vec)

        curr_buf, recv_buf = recv_buf, curr_buf

    comm.Barrier()
    elapsed = MPI.Wtime() - t_start
    return curr_buf, elapsed, compute_acc

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    seed = get_seed()

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | Size: {size}")
    print(f"Rank {rank} PID: {os.getpid()}")

    vec_len = 2_000_000
    init_val = (seed % 97) + rank * 0.5
    init_vec = np.full(vec_len, init_val, dtype=np.float64)

    rng = np.random.default_rng(seed + rank)
    mat = rng.random((1500, 1500), dtype=np.float64)
    local_vec = rng.random(1500, dtype=np.float64)

    _ = heavy_compute(mat, local_vec)

    final_ov, time_ov, _ = run_ring(comm, init_vec, mat, local_vec, overlap=True)
    final_seq, time_seq, _ = run_ring(comm, init_vec, mat, local_vec, overlap=False)

    assert np.allclose(final_ov, init_vec), f"Rank {rank}: Ring integrity failed (overlap)!"
    assert np.allclose(final_seq, init_vec), f"Rank {rank}: Ring integrity failed (serialized)!"

    max_ov = comm.reduce(time_ov, op=MPI.MAX, root=0)
    max_seq = comm.reduce(time_seq, op=MPI.MAX, root=0)

    if rank == 0:
        print("\n--- Ring Shift Latency Hiding Results (8 hops, 2M float64) ---")
        print(f"Serialized Waitall + Compute    : {max_seq:.4f} s")
        print(f"Overlapped Isend/Irecv + Compute: {max_ov:.4f} s")
        print(f"Time Saved / Speedup            : {max_seq - max_ov:.4f} s ({max_seq / max_ov:.2f}x)")
        print("All ranks verified np.allclose(final_buf, init_buf) == True.")

if __name__ == "__main__":
    main()
