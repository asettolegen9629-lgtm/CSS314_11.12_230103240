"""
Lab 4.1: Strided Column Extraction via MPI Derived Vector Datatypes
Run: mpirun --oversubscribe -np 2 python3 lab11_derived_vector.py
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
    seed = get_seed()

    rows, cols = 1000, 1000
    col_idx = seed % 1000

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | Target Col: {col_idx}")
    print(f"Rank {rank} PID: {os.getpid()}")

    col_type = MPI.DOUBLE.Create_vector(count=rows, blocklength=1, stride=cols)
    col_type.Commit()

    if rank == 0:
        rng = np.random.default_rng(seed)
        matrix = rng.random((rows, cols), dtype=np.float64)

        flat_view = matrix.ravel()
        comm.Send([flat_view[col_idx:], 1, col_type], dest=1, tag=77)
        comm.Send(np.ascontiguousarray(matrix[:, col_idx]), dest=1, tag=78)
    elif rank == 1:
        recv_col = np.empty(rows, dtype=np.float64)
        ref_col = np.empty(rows, dtype=np.float64)

        comm.Recv([recv_col, rows, MPI.DOUBLE], source=0, tag=77)
        comm.Recv(ref_col, source=0, tag=78)

        assert np.array_equal(recv_col, ref_col), "Bit-for-bit column transfer failed!"
        print(f"[VERIFIED] Rank 1 received column {col_idx} (len={rows}) with exact bit-for-bit equality.")
        print(f"First 5 elements: {recv_col[:5]}")

    col_type.Free()

if __name__ == "__main__":
    main()
