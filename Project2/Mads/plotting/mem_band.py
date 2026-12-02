import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Get sequential data
seq = pd.read_csv('Mads/Results/Final/seq_scale.csv', header=0)

# Get parallel data
par1D_z = pd.read_csv('Mads/Results/Final/par1D.csv', header=0)
par1D_x = pd.read_csv('Jacobs_God_Code/Results/par_scale_sheet_combined.csv', header=0)
par2D = pd.read_csv('Mads/Results/Final/par2D.csv', header=0)
par3D = pd.read_csv('Anton/Results/par_scale_3D.csv', header=0)

# Retrieve cores
N_cores = par1D_x["cores"].to_numpy()

# Retrieve e2e mlups
scale = 224 / 240
baseline = seq["mlup"].to_numpy() * scale
par1D_z_mem_band = par1D_z["e2e_memband_mbs"].to_numpy() * scale
par1D_x_mem_band = par1D_x["e2e_memband_mbs"].to_numpy() * scale
par2D_mem_band = par2D["e2e_memband_mbs"].to_numpy() * scale
par3D_mem_band = par3D["e2e_memband_mbs"].to_numpy() * scale

# Theoretical limit
step_cores = [1, 12, 24, 36, 48, 60, 72]
bw_per_socket = 76800  # ~76.8 GB/s per NUMA node/socket
theoretical_bw = [bw_per_socket * i for i in [1, 2, 3, 4, 5, 6, 6]]

# Construct figure
fig, ax = plt.subplots(1, 1, figsize=(12,8))

ax.plot(N_cores, par1D_z_mem_band, color='#4477AA', marker='*', ms=8, label='1D (split z)')  # Blue
ax.plot(N_cores, par1D_x_mem_band, color='#66CCEE', marker='^', ms=6, label='1D (split x)')  # Cyan
ax.plot(N_cores, par2D_mem_band,   color='#228833', marker='P', ms=6, label='2D')            # Green
ax.plot(N_cores[1:], par3D_mem_band, color='#EE6677', marker='o', ms=6, label='3D')          # Coral/Red

ax.step(step_cores, theoretical_bw, where="post", linestyle="--", color="black", label="Theoretical Memory Bandwidth")

ax.set_xticks(N_cores)
ax.set_xlabel("Number of Cores")
ax.legend()
ax.grid(alpha=0.5)
plt.savefig("Mads/Results/Figures/mem_band.png", dpi=300, bbox_inches='tight')