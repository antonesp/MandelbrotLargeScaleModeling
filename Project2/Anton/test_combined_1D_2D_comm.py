import os
import pandas as pd
import matplotlib.pyplot as plt

results_dir = "Mads/Results/scaling"

par1D_file = os.path.join(results_dir, "par1D.csv")
par2D_file = os.path.join(results_dir, "par2D.csv")

figure_dir = "Anton/Results/Figures"
os.makedirs(figure_dir, exist_ok=True)

par1D = pd.read_csv(par1D_file)
par2D = pd.read_csv(par2D_file)

required = {"comm_pts", "comm_time", "compute_time"}

for name, data in [("1D", par1D), ("2D", par2D)]:
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{name} data is missing columns: {sorted(missing)}")

par1D["comm_share"] = 100 * par1D["comm_time"] / par1D["compute_time"]
par2D["comm_share"] = 100 * par2D["comm_time"] / par2D["compute_time"]

combined = pd.concat(
    [
        par1D[["comm_pts", "comm_share"]].assign(source="1D"),
        par2D[["comm_pts", "comm_share"]].assign(source="2D"),
    ],
    ignore_index=True,
)

combined = combined.sort_values("comm_pts").reset_index(drop=True)

print(combined.to_string(index=False))

plt.figure(figsize=(8, 5))

plt.plot(
    combined["comm_pts"],
    combined["comm_share"],
    marker="o",
    linewidth=2,
    label="1D + 2D combined",
)

plt.xlabel("Communication points per iteration", fontsize=12)
plt.ylabel("Communication time [% of compute time]", fontsize=12)
plt.title("Combined 1D and 2D Communication Behaviour", fontsize=13)

plt.grid(True, linestyle=":", alpha=0.7)
plt.legend()
plt.tight_layout()

output_file = os.path.join(
    figure_dir,
    "comm_points_vs_share_1D_2D_combined.png",
)

plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved: {output_file}")
