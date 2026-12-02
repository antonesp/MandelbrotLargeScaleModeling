import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Get parallel data
par1D_z = pd.read_csv('Mads/Results/Final/par1D.csv', header=0)
par1D_x = pd.read_csv('Jacobs_God_Code/Results/par_scale_sheet_combined.csv', header=0)
par2D = pd.read_csv('Mads/Results/Final/par2D.csv', header=0)
par3D = pd.read_csv('Anton/Results/par_scale_3D.csv', header=0)

# Spread data
par2D_sp = pd.read_csv('Mads/Results/Final/par2D_spread.csv', header=0)
par1D_sp = pd.read_csv('Mads/Results/Final/par1D_spread.csv', header=0)

# Retrieve cores
N_cores = par1D_x["cores"].to_numpy()
N_cores_short = par2D_sp["cores"].to_numpy()

# Retrieve comm min
par1D_z_cmin = par1D_z["comm_time_min"].to_numpy()
par1D_x_cmin = par1D_x["comm_time_min"].to_numpy()
par2D_cmin = par2D["comm_time_min"].to_numpy()
par3D_cmin = par3D["comm_time_min"].to_numpy()

par2D_sp_cmin = par2D_sp["comm_time_min"].to_numpy()
par1D_sp_cmin = par1D_sp["comm_time_min"].to_numpy()

# Retrieve comm min
par1D_z_lmin = par1D_z["loop_time_min"].to_numpy()
par1D_x_lmin = par1D_x["loop_time_min"].to_numpy()
par2D_lmin = par2D["loop_time_min"].to_numpy()
par3D_lmin = par3D["loop_time_min"].to_numpy()

par2D_sp_lmin = par2D_sp["loop_time_min"].to_numpy()
par1D_sp_lmin = par1D_sp["loop_time_min"].to_numpy()

# # Retrieve comm max
par1D_z_cmax = par1D_z["comm_time_max"].to_numpy()
par1D_x_cmax = par1D_x["comm_time_max"].to_numpy()
par2D_cmax = par2D["comm_time_max"].to_numpy()
par3D_cmax = par3D["comm_time_max"].to_numpy()

par2D_sp_cmax = par2D_sp["comm_time_max"].to_numpy()
par1D_sp_cmax = par1D_sp["comm_time_max"].to_numpy()

# Retrieve comm max
par1D_z_lmax = par1D_z["loop_time_max"].to_numpy()
par1D_x_lmax = par1D_x["loop_time_max"].to_numpy()
par2D_lmax = par2D["loop_time_max"].to_numpy()
par3D_lmax = par3D["loop_time_max"].to_numpy()

par2D_sp_lmax = par2D_sp["loop_time_max"].to_numpy()
par1D_sp_lmax = par1D_sp["loop_time_max"].to_numpy()

# Calc min %
par1D_z_minpct = par1D_z_cmin / par1D_x_lmin *100
par1D_x_minpct = par1D_x_cmin / par1D_z_lmin *100
par2D_minpct = par2D_cmin / par2D_lmin *100
par3D_minpct = par3D_cmin / par3D_lmin *100

# Calc ratio
par1D_z_maxpct = par1D_z_cmin / par1D_z_cmax
par1D_x_maxpct = par1D_x_cmin / par1D_x_cmax
par2D_maxpct = par2D_cmin / par2D_cmax
par3D_maxpct = par3D_cmin / par3D_cmax

# Construct figure
fig, ax = plt.subplots(1, 1, figsize=(12,8))
ax.plot(N_cores, par1D_z_minpct, marker='*', ms=8, label='1D (split z)')
ax.plot(N_cores, par1D_x_minpct, marker='^', ms=6, label='1D (split x)')
ax.plot(N_cores, par2D_minpct, marker='P', ms=6, label='2D')
ax.plot(N_cores[1:], par3D_minpct, marker='+', ms=6, label='3D')


ax.set_xticks(N_cores)
ax.set_xlabel("Number of Cores")
ax.set_ylabel("Comm share of loop [%]")
ax.legend()
ax.grid(alpha=0.5)
plt.savefig("Mads/Results/Figures/comm.png", dpi=300, bbox_inches='tight')


# Construct figure
fig, ax = plt.subplots(1, 1, figsize=(12,8))
# ax.plot(N_cores, par1D_z_maxpct, marker='*', ms=8, label='1D (split z)')
# ax.plot(N_cores, par1D_x_maxpct, marker='^', ms=6, label='1D (split x)')
# ax.plot(N_cores, par2D_maxpct, marker='P', ms=6, label='2D')
# ax.plot(N_cores[1:], par3D_maxpct, marker='+', ms=6, label='3D')
ax.plot(N_cores, par1D_z_cmax, marker='*', ms=8, label='1D (split z)')
ax.plot(N_cores, par1D_x_cmax, marker='^', ms=6, label='1D (split x)')
ax.plot(N_cores, par2D_cmax, marker='P', ms=6, label='2D')
ax.plot(N_cores[1:], par3D_cmax, marker='+', ms=6, label='3D')

ax.set_xticks(N_cores)
ax.set_xlabel("Number of Cores")
# ax.set_ylabel("Comm share of loop [%]")
ax.legend()
ax.grid(alpha=0.5)
plt.savefig("Mads/Results/Figures/comm_ratio.png", dpi=300, bbox_inches='tight')