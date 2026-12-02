import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Get parallel data
par2D = pd.read_csv('Mads/Results/Final/par2D_weak.csv', header=0)

# Retrieve cores
N_cores = par2D["cores"].to_numpy()

# Retrieve e2e mlups
par2D_mlup = par2D["e2e_mlup"].to_numpy()

# Calculate efficiency
par2D_eff = par2D_mlup / (par2D_mlup[0] * N_cores)

# Construct figure
fig, ax = plt.subplots(1, 1, figsize=(12,8))
ax.hlines(y=1.0, xmin=1.0, xmax=72.0, linestyle='--', color='black', label='Reference')
ax.plot(N_cores, par2D_eff, marker='P', ms=6, label='2D')

ax.set_xticks(N_cores)
ax.set_xlabel("Number of Cores")
ax.set_xlim((0, 72))

ax.legend()
ax.grid(alpha=0.5)
plt.savefig("Mads/Results/Figures/weak_scaling.png", dpi=300, bbox_inches='tight')
