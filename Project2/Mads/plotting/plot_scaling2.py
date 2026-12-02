import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

directory = "Mads/Results/Final"

# Standard sequential baseline (14-column CSV with header)
seq_df = pd.read_csv(os.path.join(directory, "seq_scale.csv"))
seq_cores = seq_df["cores"].iloc[0]
seq_mlup = seq_df["mlup"].iloc[0]
seq_mem_bw = seq_df["memband_mbs"].iloc[0]
N_int_val = int(seq_df["N_int"].iloc[0])

# Numba baseline (first row of par2D_numba.csv)
numba_df = pd.read_csv(os.path.join(directory, "par2D_numba.csv"))
numba_cores = numba_df["cores"].iloc[0]
numba_mlup = numba_df["mlup"].iloc[0]
numba_mem_bw = numba_df["memband_mbs"].iloc[0]

# Tuple format: (filename, label, color, marker, linestyle, base_cores, base_mlup, base_mem_bw, skip_first_row)
datasets = [
    ("par1D.csv",        "1D (Sausage)", "tab:green",  "o", "-",  seq_cores,   seq_mlup,   seq_mem_bw,   False),
    ("par1D_spread.csv", "1D Spread",    "tab:olive",  "s", "--", seq_cores,   seq_mlup,   seq_mem_bw,   False),
    ("par2D.csv",        "2D (Sheet)",   "tab:red",    "D", "-",  seq_cores,   seq_mlup,   seq_mem_bw,   False),
    ("par2D_spread.csv", "2D Spread",    "tab:orange", "^", "--", seq_cores,   seq_mlup,   seq_mem_bw,   False),
    ("par2D_numba.csv",  "2D Numba",     "tab:blue",   "P", "-",  numba_cores, numba_mlup, numba_mem_bw, True),
]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))
all_cores_list = [np.array([seq_cores, numba_cores])]

for filename, label, color, marker, linestyle, base_c, base_m, base_bw, skip_first in datasets:
    df = pd.read_csv(os.path.join(directory, filename))
    if skip_first:
        df = df.iloc[1:]  # Avoid duplicating the baseline row already in the file

    cores = np.insert(df["cores"].to_numpy(), 0, base_c)
    mlups = np.insert(df["mlup"].to_numpy(), 0, base_m)
    mem_bw = np.insert(df["memband_mbs"].to_numpy(), 0, base_bw)

    speedup = mlups / base_m
    efficiency = speedup / cores
    all_cores_list.append(cores)

    ax1.plot(cores, speedup, marker=marker, linestyle=linestyle, linewidth=2, label=label, color=color)
    ax2.plot(cores, efficiency, marker=marker, linestyle=linestyle, linewidth=2, label=label, color=color)
    ax3.plot(cores, mem_bw, marker=marker, linestyle=linestyle, linewidth=2, label=label, color=color)

all_cores = np.unique(np.concatenate(all_cores_list))

# Plot 1: Strong Scaling (Speedup)
ax1.plot(all_cores, all_cores, linestyle=":", linewidth=2, label="Ideal Scaling", color="black")
ax1.set_xlabel("Number of Cores", fontsize=12)
ax1.set_ylabel("Speedup (vs. Own 1-Core Baseline)", fontsize=12)
ax1.set_title(f"Strong Scaling (N_int = {N_int_val})", fontsize=13)
ax1.set_xticks(all_cores)
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend(fontsize=9.5)

# Plot 2: Parallel Efficiency
ax2.axhline(y=1.0, linestyle=":", linewidth=2, label="Ideal Efficiency (100%)", color="black")
ax2.set_xlabel("Number of Cores", fontsize=12)
ax2.set_ylabel("Parallel Efficiency", fontsize=12)
ax2.set_title("Parallel Efficiency", fontsize=13)
ax2.set_xticks(all_cores)
ax2.set_ylim(0, 1.3)
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend(fontsize=9.5)

# Plot 3: Measured Memory Bandwidth
ax3.set_xlabel("Number of Cores", fontsize=12)
ax3.set_ylabel("Memory Bandwidth [MB/s]", fontsize=12)
ax3.set_title("Measured Memory Bandwidth", fontsize=13)
ax3.set_xticks(all_cores)
ax3.grid(True, linestyle=":", alpha=0.7)
ax3.legend(fontsize=9.5)

plt.tight_layout()
os.makedirs("Mads/Results/Figures", exist_ok=True)
plt.savefig("Mads/Results/Figures/scaling_and_bandwidth.png", dpi=300)
# plt.show()