import numpy as np
from mpi4py import MPI
from time import perf_counter

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
cores = comm.Get_size()

# ------------------------------------------------------------
# Benchmark parameters
# ------------------------------------------------------------
array_mib = 256*2
iterations = 150
trials = 3

bytes_per_double = 8
n = array_mib * 1024**2 // bytes_per_double

# ------------------------------------------------------------
# Allocate arrays
# ------------------------------------------------------------
src = np.ones(n, dtype=np.float64)
dst = np.empty(n, dtype=np.float64)

# STREAM-Copy-style logical traffic:
#   8 B read from src
# + 8 B written to dst
# = 16 B per element
bytes_per_copy_per_rank = n * 16
bytes_per_copy_total = bytes_per_copy_per_rank * cores

# ------------------------------------------------------------
# Warm-up
# ------------------------------------------------------------
np.copyto(dst, src)
comm.Barrier()

bandwidths = []

# ------------------------------------------------------------
# Timed trials
# ------------------------------------------------------------
for trial in range(trials):

    # All ranks begin the measured section together.
    comm.Barrier()

    t0 = perf_counter()

    for _ in range(iterations):
        np.copyto(dst, src)

    local_time = perf_counter() - t0

    # Collect elapsed time from every rank.
    rank_times = comm.gather(local_time, root=0)

    if rank == 0:
        # The parallel operation is complete only when the slowest rank finishes.
        total_time = max(rank_times)

        total_bytes = bytes_per_copy_total * iterations
        bandwidth = total_bytes / total_time / 1e9
        bandwidths.append(bandwidth)

        fastest = min(rank_times)
        slowest = max(rank_times)
        mean_time = np.mean(rank_times)

        print(f"\nTrial {trial + 1}")
        print(f"Rank times: {[round(t, 6) for t in rank_times]}")
        print(f"Fastest rank: {fastest:.6f} s")
        print(f"Mean rank:    {mean_time:.6f} s")
        print(f"Slowest rank: {slowest:.6f} s")
        print(f"Bandwidth:    {bandwidth:.2f} GB/s")

# ------------------------------------------------------------
# Final result
# ------------------------------------------------------------
if rank == 0:
    median_bandwidth = np.median(bandwidths)

    print("\n========================================")
    print(f"Cores: {cores}")
    print(f"Median bandwidth: {median_bandwidth:.2f} GB/s")
    print("========================================")
