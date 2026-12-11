"""
Lab 3.3: 2D Halo Exchange (Ghost-Cell Stencil) with Cartesian Topology
Run: mpirun --oversubscribe -np 6 python3 lab10_stencil_2d.py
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
    size = comm.Get_size()
    seed = get_seed()

    dims = MPI.Compute_dims(size, 2)
    cart_comm = comm.Create_cart(dims, periods=[True, True], reorder=True)
    rank = cart_comm.Get_rank()
    coords = cart_comm.Get_coords(rank)

    north, south = cart_comm.Shift(0, 1)
    west, east = cart_comm.Shift(1, 1)

    if rank == 0:
        print(f"User: {getpass.getuser()} | Host: {socket.gethostname()} | Seed S: {seed} | Cart Dims: {dims}")
    print(f"CartRank {rank} (World {world_rank}, PID {os.getpid()}) Coords={coords} -> "
          f"N:{north}, S:{south}, W:{west}, E:{east}")

    u = np.zeros((66, 66), dtype=np.float64)
    init_val = (seed % 50) + rank * 3.14
    u[1:-1, 1:-1] = init_val
    u_next = np.zeros_like(u)

    init_global_mass = cart_comm.allreduce(np.sum(u[1:-1, 1:-1]), op=MPI.SUM)

    for step in range(251):
        if step in (0, 125, 250):
            curr_mass = cart_comm.allreduce(np.sum(u[1:-1, 1:-1]), op=MPI.SUM)
            abs_drift = abs(curr_mass - init_global_mass)
            rel_drift = abs_drift / abs(init_global_mass)
            assert np.isclose(curr_mass, init_global_mass, rtol=1e-12, atol=1e-8), (
                f"Conservation violated at step {step}: abs_drift={abs_drift}"
            )
            if rank == 0:
                print(f"Step {step:<3} | Global Mass: {curr_mass:.10f} | "
                      f"Abs Drift: {abs_drift:.3e} | Rel Drift: {rel_drift:.3e} -> OK")
            if step == 250:
                break

        cart_comm.Sendrecv(sendbuf=u[1, 1:-1].copy(), dest=north, sendtag=1,
                           recvbuf=u[-1, 1:-1], source=south, recvtag=1)
        cart_comm.Sendrecv(sendbuf=u[-2, 1:-1].copy(), dest=south, sendtag=2,
                           recvbuf=u[0, 1:-1], source=north, recvtag=2)

        send_west = np.ascontiguousarray(u[1:-1, 1])
        recv_east = np.empty(64, dtype=np.float64)
        cart_comm.Sendrecv(sendbuf=send_west, dest=west, sendtag=3,
                           recvbuf=recv_east, source=east, recvtag=3)
        u[1:-1, -1] = recv_east

        send_east = np.ascontiguousarray(u[1:-1, -2])
        recv_west = np.empty(64, dtype=np.float64)
        cart_comm.Sendrecv(sendbuf=send_east, dest=east, sendtag=4,
                           recvbuf=recv_west, source=west, recvtag=4)
        u[1:-1, 0] = recv_west

        u_next[1:-1, 1:-1] = 0.2 * (
            u[1:-1, 1:-1] +
            u[:-2, 1:-1] +
            u[2:, 1:-1] +
            u[1:-1, :-2] +
            u[1:-1, 2:]
        )
        u, u_next = u_next, u

if __name__ == "__main__":
    main()
