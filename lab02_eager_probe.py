"""
Lab 1.2: Eager Limit Threshold & The Synchronous Deadlock Trap
Run: python3 lab02_eager_probe.py
"""

import sys
import os
import socket
import getpass
import hashlib
import subprocess
import numpy as np

def get_seed():
    raw = f"{getpass.getuser()}@{socket.gethostname()}".encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)

def mpi_worker_deadlock(n):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    peer = 1 - rank

    send_buf = np.full(n, rank, dtype=np.int64)
    recv_buf = np.empty(n, dtype=np.int64)

    comm.Send(send_buf, dest=peer, tag=10)
    comm.Recv(recv_buf, source=peer, tag=10)

def mpi_worker_sendrecv(n):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    peer = 1 - rank
    seed = get_seed()

    if rank == 0:
        print(f"[Sendrecv Worker] User: {getpass.getuser()} | Host: {socket.gethostname()} | S: {seed}")
    print(f"[Sendrecv Worker] Rank {rank} PID: {os.getpid()}")

    send_val = seed + rank
    send_buf = np.full(n, send_val, dtype=np.int64)
    recv_buf = np.empty(n, dtype=np.int64)

    comm.Sendrecv(sendbuf=send_buf, dest=peer, sendtag=10,
                  recvbuf=recv_buf, source=peer, recvtag=10)

    expected_val = seed + peer
    expected_buf = np.full(n, expected_val, dtype=np.int64)

    recv_hash = hashlib.sha256(recv_buf.tobytes()).hexdigest()
    exp_hash = hashlib.sha256(expected_buf.tobytes()).hexdigest()

    assert recv_hash == exp_hash, f"Rank {rank}: Checksum mismatch!"
    print(f"[Sendrecv Worker] Rank {rank} verified SHA-256 against S+{peer}: {recv_hash[:16]}... OK")

def orchestrator():
    seed = get_seed()
    print("=== Lab 1.2 Eager Limit Probe ===")
    print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed}\n")

    low_k, high_k = 4, 20
    deadlock_k = None

    while low_k <= high_k:
        mid_k = (low_k + high_k) // 2
        n = 1 << mid_k
        bytes_size = n * 8
        cmd = ["mpirun", "--oversubscribe", "-np", "2", sys.executable, __file__, "deadlock", str(n)]
        try:
            subprocess.run(cmd, timeout=2.0, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"k={mid_k:<2} (N={n:<8}, {bytes_size:<9} bytes) -> PASSED (Eager)")
            low_k = mid_k + 1
        except subprocess.TimeoutExpired:
            print(f"k={mid_k:<2} (N={n:<8}, {bytes_size:<9} bytes) -> DEADLOCK (Rendezvous)")
            deadlock_k = mid_k
            high_k = mid_k - 1

    if deadlock_k is not None:
        boundary_bytes = (1 << deadlock_k) * 8
        prev_bytes = (1 << (deadlock_k - 1)) * 8
        print(f"\n[RESULT] Deadlock boundary detected between {prev_bytes} bytes and {boundary_bytes} bytes (2^{deadlock_k} int64).")
    else:
        print("\n[RESULT] No deadlock occurred up to 2^20 elements.")

    print("\n--- Running Fixed Sendrecv Verification (N = 2^20) ---")
    subprocess.run(["mpirun", "--oversubscribe", "-np", "2", sys.executable, __file__, "sendrecv", str(1 << 20)], check=True)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "deadlock":
        mpi_worker_deadlock(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "sendrecv":
        mpi_worker_sendrecv(int(sys.argv[2]))
    else:
        orchestrator()
