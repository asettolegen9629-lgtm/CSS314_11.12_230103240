"""
Lab 2.1: Wildcard Tag Collision & Out-of-Order Envelope Matching
Run: mpirun --oversubscribe -np 5 python3 lab05_tag_forensics.py
"""

import os
import time
import socket
import getpass
import hashlib
from mpi4py import MPI

def get_seed():
    raw = f"{getpass.getuser()}@{socket.gethostname()}".encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)

def faulty_run(comm, seed):
    rank = comm.Get_rank()
    size = comm.Get_size()
    num_workers = size - 1

    if rank == 0:
        results = {}
        out_of_order = False
        seen_phase2 = False
        for step in range(num_workers * 2):
            status = MPI.Status()
            val = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
            tag = status.Get_tag()
            if tag == 2:
                seen_phase2 = True
            elif tag == 1 and seen_phase2:
                out_of_order = True
            results[(status.Get_source(), step)] = val
        return out_of_order
    else:
        for phase in [1, 2]:
            if rank == 1 and phase == 1:
                time.sleep(0.005)
            payload = seed + rank * 100 + phase
            comm.send(payload, dest=0, tag=phase)
        return None

def fixed_run(comm, seed):
    rank = comm.Get_rank()
    size = comm.Get_size()
    num_workers = size - 1

    if rank == 0:
        phase_results = {1: {}, 2: {}}
        for phase in [1, 2]:
            for _ in range(num_workers):
                status = MPI.Status()
                comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=status)
                src = status.Get_source()
                val = comm.recv(source=src, tag=phase)
                phase_results[phase][src] = val
        return phase_results
    else:
        for phase in [1, 2]:
            if rank == 1 and phase == 1:
                time.sleep(0.005)
            payload = seed + rank * 100 + phase
            comm.send(payload, dest=0, tag=phase)
        return None

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    seed = get_seed()

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed}")
    print(f"Rank {rank} PID: {os.getpid()}")

    corrupted_count = 0
    trials = 20

    for _ in range(trials):
        comm.Barrier()
        ooo = faulty_run(comm, seed)
        if rank == 0 and ooo:
            corrupted_count += 1

    if rank == 0:
        print(f"\n[FAULTY SNIPPET] Out-of-order phase arrivals observed in {corrupted_count}/{trials} runs.")

    comm.Barrier()
    reconstructed = fixed_run(comm, seed)
    if rank == 0:
        print("[FIXED REFACTOR] Deterministic phase reconstruction:")
        for phase in [1, 2]:
            for src in sorted(reconstructed[phase]):
                expected = seed + src * 100 + phase
                assert reconstructed[phase][src] == expected
            print(f"  Phase {phase}: {reconstructed[phase]} -> VERIFIED")

if __name__ == "__main__":
    main()
