"""
Lab 4.3: Parallel Binary File I/O with Collective File Views
Run: mpirun --oversubscribe -np 4 python3 lab13_mpi_io.py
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

    filename = f"output_{seed}.bin"
    chunk_len = 25_000

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | File: {filename}")
    print(f"Rank {rank} PID: {os.getpid()}")

    local_arr = seed + rank * 100_000 + np.arange(chunk_len, dtype=np.int64)

    fh = MPI.File.Open(comm, filename, MPI.MODE_WRONLY | MPI.MODE_CREATE)
    disp = rank * chunk_len * 8
    fh.Set_view(disp=disp, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    fh.Write_all(local_arr)
    fh.Close()

    comm.Barrier()

    if rank == 0:
        read_back = np.fromfile(filename, dtype=np.int64)
        expected = np.concatenate([
            seed + r * 100_000 + np.arange(chunk_len, dtype=np.int64)
            for r in range(size)
        ])

        assert read_back.size == chunk_len * size, f"Unexpected element count: {read_back.size}"
        assert np.array_equal(read_back, expected), "Binary readback content mismatch!"
        print(f"[VERIFIED] Read back {read_back.size:,} int64 elements cleanly. Contiguous & strictly ordered.")

        os.remove(filename)
        print(f"[CLEANUP] Removed {filename}.")

if __name__ == "__main__":
    main()
