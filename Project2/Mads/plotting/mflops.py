from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Resolve paths relative to Mads/plotting/mflops.py
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "Results" / "scaling"
fig_dir = base_dir / "Results" / "Figures"
fig_dir.mkdir(parents=True, exist_ok=True)

# Load datasets (extract column headers from par2D.csv for par2D_numba_1.csv)
cols = pd.read_csv(data_dir / "par2D.csv").columns.tolist()

df_par1d = pd.read_csv(data_dir / "par1D.csv")
df_par1d_spread = pd.read_csv(data_dir / "par1D_spread.csv")
df_par2d = pd.read_csv(data_dir / "par2D.csv")
df_par2d_spread = pd.read_csv(data_dir / "par2D_spread.csv")
df_par2d_numba = pd.read_csv(data_dir / "par2D_numba.csv")
df_par2d_numba_1 = pd.read_csv(data_dir / "par2D_numba_1.csv", header=None, names=cols)

# Combine par2D_numba with its 1-core run
df_par2d_numba_full = (
    pd.concat([df_par2d_numba_1, df_par2d_numba], ignore_index=True)
    .sort_values("cores")
)

# Set up plot style
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

series = [
    # (df_par2d_numba_full, "par2D (Numba + 1-core)", "o-", "#1f77b4", 2.2),
    (df_par2d, "par2D (Default)", "s-", "#ff7f0e", 2.0),
    (df_par2d_spread, "par2D (Spread)", "s--", "#2ca02c", 2.0),
    (df_par1d_spread, "par1D (Spread)", "^--", "#d62728", 2.0),
    (df_par1d, "par1D (Default)", "^-", "#9467bd", 2.0),
]

for df, label, style, color, lw in series:
    ax.plot(df["cores"], df["mflops"], style, label=label, color=color, linewidth=lw, markersize=6)

ax.set_title("Computational Performance (MFLOPS) vs. Core Count", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Number of Cores", fontsize=12)
ax.set_ylabel("MFLOPS", fontsize=12)
ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48])
ax.set_xlim(0, 50)
# ax.set_ylim(0, 22000)
ax.yaxis.set_major_formatter("{x:,.0f}")
ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=10, loc="upper left")
ax.grid(True, linestyle=":", alpha=0.7)

plt.tight_layout()
plt.savefig(fig_dir / "mflops_comparison.png", dpi=150)
plt.show()