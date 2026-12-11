"""
Lab 3.2: Parallel Monte Carlo Integration with Sub-Stream Independence
Run: mpirun --oversubscribe -np 8 python3 lab09_mc_integral.py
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

    root_ss = np.random.SeedSequence(seed)
    child_seeds = root_ss.spawn(size)
    my_ss = child_seeds[rank]
    rng = np.random.default_rng(my_ss)

    if rank == 0:
        print("\nSpawned SeedSequence Entropy Keys:")
        for r, cs in enumerate(child_seeds):
            print(f"  Rank {r}: entropy={cs.entropy}, spawn_key={cs.spawn_key}")

    n_local = 2_500_000
    batch_size = 500_000
    local_sum = 0.0
    local_sum_sq = 0.0

    for _ in range(n_local // batch_size):
        x = rng.random((batch_size, 5), dtype=np.float64)
        r2 = np.sum(x ** 2, axis=1)
        arg = x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] * x[:, 4]
        f_vals = np.exp(-r2) * np.cos(arg)

        local_sum += np.sum(f_vals)
        local_sum_sq += np.sum(f_vals ** 2)

    local_stats = np.array([local_sum, local_sum_sq], dtype=np.float64)
    global_stats = np.zeros(2, dtype=np.float64)
    comm.Allreduce(local_stats, global_stats, op=MPI.SUM)

    total_samples = n_local * size
    global_mean = global_stats[0] / total_samples
    pooled_var = (global_stats[1] - (global_stats[0] ** 2) / total_samples) / (total_samples - 1)
    std_err = np.sqrt(pooled_var / total_samples)

    z_99 = 2.5758293035489004
    ci_low = global_mean - z_99 * std_err
    ci_high = global_mean + z_99 * std_err

    if rank == 0:
        print(f"\n--- 5D Monte Carlo Integration Results ({total_samples:,} total samples) ---")
        print(f"Integral Estimate (I) : {global_mean:.10f}")
        print(f"Pooled Sample Variance: {pooled_var:.10f}")
        print(f"Standard Error        : {std_err:.10e}")
        print(f"99% Confidence Int.   : [{ci_low:.10f}, {ci_high:.10f}]")

if __name__ == "__main__":
    main()
