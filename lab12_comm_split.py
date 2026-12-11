"""
Lab 4.2: Communicator Splitting & Hierarchical Aggregation
Run: mpirun --oversubscribe -np 8 python3 lab12_comm_split.py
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
    world_rank = comm.Get_rank()
    seed = get_seed()

    color = world_rank % 2
    sub_comm = comm.Split(color=color, key=world_rank)
    sub_rank = sub_comm.Get_rank()
    sub_size = sub_comm.Get_size()

    shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    shm_rank = shm_comm.Get_rank()

    rng = np.random.default_rng(seed + world_rank)
    local_vec = rng.random(500, dtype=np.float64)
    exscan_vec = np.zeros(500, dtype=np.float64)

    sub_comm.Exscan(local_vec, exscan_vec, op=MPI.SUM)

    group_total = np.zeros(500, dtype=np.float64)
    if sub_rank == sub_size - 1:
        group_total = exscan_vec + local_vec
    sub_comm.Bcast(group_total, root=sub_size - 1)

    remote_leader = 1 if color == 0 else 0
    inter_comm = sub_comm.Create_intercomm(local_leader=0, peer_comm=comm, remote_leader=remote_leader, tag=99)

    peer_total = np.zeros(500, dtype=np.float64)
    if sub_rank == 0:
        inter_comm.Sendrecv(sendbuf=group_total, dest=0, sendtag=55,
                            recvbuf=peer_total, source=0, recvtag=55)

    sub_comm.Bcast(peer_total, root=0)
    inter_checksum = float(np.sum(peer_total))

    row_info = (world_rank, os.getpid(), color, sub_rank, shm_rank, inter_checksum)
    all_rows = comm.gather(row_info, root=0)

    if world_rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed}")
        print("-" * 82)
        print(f"{'WorldRank':<10} | {'PID':<8} | {'Color':<6} | {'SubRank':<8} | {'ShmRank':<8} | {'Peer Group Checksum'}")
        print("-" * 82)
        for r in sorted(all_rows, key=lambda x: x[0]):
            print(f"{r[0]:<10} | {r[1]:<8} | {r[2]:<6} | {r[3]:<8} | {r[4]:<8} | {r[5]:.10f}")

    inter_comm.Free()
    shm_comm.Free()
    sub_comm.Free()

if __name__ == "__main__":
    main()
