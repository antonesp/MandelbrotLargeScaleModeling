import pandas as pd
import matplotlib.pyplot as plt

# CSV files produced by the three batch jobs
files = [
    "Anton/Results/memory_copy_1node.csv",
    "Anton/Results/memory_copy_2nodes.csv",
    "Anton/Results/memory_copy_3nodes.csv",
]

# Read and combine all results
df = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)

# Sort so each line is plotted in increasing core count
df = df.sort_values(["active_sockets", "cores_per_socket"])

# Plot one curve for each number of active sockets
plt.figure(figsize=(10, 6))

for sockets, group in df.groupby("active_sockets"):
    plt.plot(
        group["cores_per_socket"],
        group["median_bandwidth_GBs"],
        marker="o",
        label=f"{sockets} socket" if sockets == 1 else f"{sockets} sockets",
    )

plt.xlabel("Cores per Socket")
plt.ylabel("Memory Bandwidth [GB/s]")
plt.title("Measured Memory Bandwidth Scaling")
plt.xticks(range(1, 13))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("Anton/Results/memory_bandwidth_scaling.png", dpi=300)
plt.show()
