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
baseline = seq["mlup"].to_numpy()
par1D_z_mlup = par1D_z["e2e_mlup"].to_numpy()
par1D_x_mlup = par1D_x["e2e_mlup"].to_numpy()
par2D_mlup = par2D["e2e_mlup"].to_numpy()
par3D_mlup = par3D["e2e_mlup"].to_numpy()

# Calculate efficiency
par1D_z_speed = par1D_z_mlup / (baseline * N_cores)
par1D_x_speed = par1D_x_mlup / (baseline * N_cores)
par2D_speed = par2D_mlup / (baseline * N_cores)
par3D_speed = par3D_mlup / (baseline * N_cores[1:])

# Construct figure
fig, ax = plt.subplots(1, 1, figsize=(12,8))
ax.hlines(y=1.0, xmin=4.0, xmax=72.0, linestyle='--', color='black', label='Reference')
ax.plot(N_cores, par1D_z_speed, marker='*', ms=8, label='1D (split z)')
ax.plot(N_cores, par1D_x_speed, marker='^', ms=6, label='1D (split x)')
ax.plot(N_cores, par2D_speed, marker='P', ms=6, label='2D')
ax.plot(N_cores[1:], par3D_speed, marker='+', ms=6, label='3D')

ax.set_xticks(N_cores)
ax.set_xlabel("Number of Cores")
ax.legend()
ax.grid(alpha=0.5)
plt.savefig("Mads/Results/Figures/par_eff.png", dpi=300, bbox_inches='tight')
