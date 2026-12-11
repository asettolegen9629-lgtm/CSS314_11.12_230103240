"""
Lab 1.1: Process Identity, Oversubscription & Pinning Telemetry

Terminal Diagnostic & Analysis:
1. Parent PID (PPID) Structure:
   When launched via mpirun/mpiexec, the MPI runtime process manager (prterun/orted in OpenMPI)
   spawns all local worker ranks as child processes. Consequently, all 6 ranks share the exact
   same PPID belonging to the local PRRTE/OpenMPI daemon (PPID 91330 in the first run and
   PPID 91337 in the second run).

2. CPU Affinity & Mapping Comparison on macOS (Apple Silicon):
   - Default run (`--oversubscribe -np 6`) vs. `--map-by slot`: On macOS (Darwin), the XNU kernel
     does not expose POSIX `sched_getaffinity` or hardware core-pinning APIs (`hwloc` reports no OS
     binding support). Therefore, `--bind-to core` is rejected by PRRTE, whereas `--map-by slot`
     distributes ranks across logical slots cleanly while reporting `['N/A (macOS/Darwin)']` for
     the OS affinity mask in both runs.

Captured Terminal Output:
(base) a.g@MacBook-Pro-Ajgerim Desktop % mpirun --oversubscribe -np 6 python3 lab01_topology.py
User: a.g | Host: MacBook-Pro-Ajgerim.local | Seed S: 4294031252 | Total Ranks: 6
----------------------------------------------------------------------------------------
Rank   | PID      | PPID     | Processor Name             | CPU Affinity
----------------------------------------------------------------------------------------
0      | 91331    | 91330    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
1      | 91332    | 91330    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
2      | 91333    | 91330    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
3      | 91334    | 91330    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
4      | 91335    | 91330    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
5      | 91336    | 91330    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']

(base) a.g@MacBook-Pro-Ajgerim Desktop % mpirun --oversubscribe --map-by slot -np 6 python3 lab01_topology.py
User: a.g | Host: MacBook-Pro-Ajgerim.local | Seed S: 4294031252 | Total Ranks: 6
----------------------------------------------------------------------------------------
Rank   | PID      | PPID     | Processor Name             | CPU Affinity
----------------------------------------------------------------------------------------
0      | 91338    | 91337    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
1      | 91339    | 91337    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
2      | 91340    | 91337    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
3      | 91341    | 91337    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
4      | 91342    | 91337    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
5      | 91343    | 91337    | MacBook-Pro-Ajgerim.local  | ['N/A (macOS/Darwin)']
"""

import os
import socket
import getpass
import hashlib
from mpi4py import MPI

try:
    import psutil
except ImportError:
    psutil = None

def get_seed():
    raw = f"{getpass.getuser()}@{socket.gethostname()}".encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)

def get_affinity():
    if hasattr(os, "sched_getaffinity"):
        return sorted(list(os.sched_getaffinity(0)))
    if psutil is not None:
        proc = psutil.Process()
        if hasattr(proc, "cpu_affinity"):
            return sorted(proc.cpu_affinity())
    return ["N/A (macOS/Darwin)"]

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    user = getpass.getuser()
    host = socket.gethostname()
    seed = get_seed()

    info = {
        "rank": rank,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "proc_name": MPI.Get_processor_name(),
        "affinity": get_affinity()
    }

    all_info = comm.gather(info, root=0)

    if rank == 0:
        print(f"User: {user} | Host: {host} | Seed S: {seed} | Total Ranks: {size}")
        print("-" * 88)
        print(f"{'Rank':<6} | {'PID':<8} | {'PPID':<8} | {'Processor Name':<26} | {'CPU Affinity'}")
        print("-" * 88)
        for item in sorted(all_info, key=lambda x: x["rank"]):
            print(f"{item['rank']:<6} | {item['pid']:<8} | {item['ppid']:<8} | "
                  f"{item['proc_name']:<26} | {item['affinity']}")

if __name__ == "__main__":
    main()