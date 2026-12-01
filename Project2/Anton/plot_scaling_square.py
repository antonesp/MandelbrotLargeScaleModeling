import os
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
square_file = "Anton/Results/par_scale_square.csv"

mads_directory = "Mads/Results"
sausage_file = os.path.join(mads_directory, "scaling/par1D.csv")
sheet_file = os.path.join(mads_directory, "scaling/par2D.csv")

# Common sequential baseline
seq_file = os.path.join(mads_directory, "scaling/seq_scale.csv")

figure_directory = "Anton/Results/Figures"
os.makedirs(figure_directory, exist_ok=True)


# ---------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------
# Original 14-column format used by the scaling jobs.
BASE_COLUMNS = [
    "cores",
    "N_int",
    "dx",
    "true_error",
    "steady_error",
    "it",
    "compute_time",
    "overhead_time",
    "comm_time",
    "iter_per_s",
    "grid_kb",
    "mlup",
    "memband_mbs",
    "mflops",
]

# The current square jobs append these fields after the original 14.
SQUARE_EXTRA_COLUMNS = [
    "max_mem_mb",
    "comm_points_per_iter",
    "total_time",
]


def read_csv_with_header_repair(filename):
    """
    Read a scaling CSV with pandas.

    Older combined square CSVs can have a 14-column header even though each
    data row already contains the three newer fields:
        max_mem_mb, comm_points_per_iter, total_time

    Detect that case and repair the column names before returning a DataFrame.
    """
    with open(filename, "r") as f:
        header = f.readline().strip().split(",")
        first_data_row = f.readline().strip().split(",")

    n_header = len(header)
    n_values = len(first_data_row)

    if n_values == n_header:
        return pd.read_csv(filename)

    # Known square-scaling transition:
    # 14 header names but 17 values in each row.
    if n_header == len(BASE_COLUMNS) and n_values == len(BASE_COLUMNS) + 3:
        columns = BASE_COLUMNS + SQUARE_EXTRA_COLUMNS

        return pd.read_csv(
            filename,
            skiprows=1,
            header=None,
            names=columns,
        )

    raise ValueError(
        f"{filename}: header has {n_header} columns but data rows have "
        f"{n_values} values. Update the CSV header or extend the loader."
    )


def load_parallel(filename):
    """Load and sort one parallel scaling dataset."""
    data = read_csv_with_header_repair(filename)

    required = {
        "cores",
        "N_int",
        "compute_time",
        "comm_time",
        "mlup",
        "memband_mbs",
        "mflops",
    }

    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {sorted(missing)}"
        )

    return data.sort_values("cores").reset_index(drop=True)


def load_sequential(filename):
    """Load the common sequential baseline."""
    data = read_csv_with_header_repair(filename)

    required = {"cores", "N_int", "mlup", "memband_mbs", "mflops"}
    missing = required.difference(data.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError(f"{filename} contains no data rows")

    return data.iloc[0]


def scaling_metrics(data, seq_data):
    """Add the sequential baseline and calculate speedup and efficiency."""
    seq_cores = float(seq_data["cores"])
    seq_mlup = float(seq_data["mlup"])
    seq_mem_bw = float(seq_data["memband_mbs"])
    seq_mflops = float(seq_data["mflops"])

    baseline = pd.DataFrame(
        {
            "cores": [seq_cores],
            "mlup": [seq_mlup],
            "memband_mbs": [seq_mem_bw],
            "mflops": [seq_mflops],
        }
    )

    combined = pd.concat(
        [
            baseline,
            data[["cores", "mlup", "memband_mbs", "mflops"]],
        ],
        ignore_index=True,
    )

    combined = combined.sort_values("cores").reset_index(drop=True)

    combined["speedup"] = combined["mlup"] / seq_mlup
    combined["efficiency"] = (
        combined["speedup"] / combined["cores"]
    )

    return combined


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
par3D_data = load_parallel(square_file)
par2D_data = load_parallel(sheet_file)
par1D_data = load_parallel(sausage_file)
seq_data = load_sequential(seq_file)

N_int_val = int(seq_data["N_int"])

square_metrics = scaling_metrics(par3D_data, seq_data)
sheet_metrics = scaling_metrics(par2D_data, seq_data)
sausage_metrics = scaling_metrics(par1D_data, seq_data)

all_cores = sorted(
    pd.concat(
        [
            square_metrics["cores"],
            sheet_metrics["cores"],
            sausage_metrics["cores"],
        ],
        ignore_index=True,
    ).unique()
)


# ---------------------------------------------------------------------
# Figure 1: Strong scaling, efficiency, memory bandwidth
# ---------------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5))

# Strong scaling
ax1.plot(
    square_metrics["cores"],
    square_metrics["speedup"],
    marker="o",
    linewidth=2,
    label="Parallel (3D)",
)
ax1.plot(
    sheet_metrics["cores"],
    sheet_metrics["speedup"],
    marker="s",
    linewidth=2,
    label="Parallel (2D)",
)
ax1.plot(
    sausage_metrics["cores"],
    sausage_metrics["speedup"],
    marker="D",
    linewidth=2,
    label="Parallel (1D)",
)
ax1.plot(
    all_cores,
    all_cores,
    linestyle="--",
    linewidth=2,
    label="Ideal Scaling",
)

ax1.set_xlabel("Number of Cores", fontsize=12)
ax1.set_ylabel("Speedup", fontsize=12)
ax1.set_title(f"Strong Scaling (N_int = {N_int_val})", fontsize=13)
ax1.set_xticks(all_cores)
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend(fontsize=9)


# Parallel efficiency
ax2.plot(
    square_metrics["cores"],
    square_metrics["efficiency"],
    marker="o",
    linewidth=2,
    label="Parallel (3D)",
)
ax2.plot(
    sheet_metrics["cores"],
    sheet_metrics["efficiency"],
    marker="s",
    linewidth=2,
    label="Parallel (2D)",
)
ax2.plot(
    sausage_metrics["cores"],
    sausage_metrics["efficiency"],
    marker="D",
    linewidth=2,
    label="Parallel (1D)",
)
ax2.axhline(
    y=1.0,
    linestyle="--",
    linewidth=2,
    label="Ideal Efficiency (100%)",
)

ax2.set_xlabel("Number of Cores", fontsize=12)
ax2.set_ylabel("Efficiency", fontsize=12)
ax2.set_title("Parallel Efficiency", fontsize=13)
ax2.set_xticks(all_cores)
ax2.set_ylim(0, 1.1)
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend(fontsize=9)


# Memory bandwidth
ax3.plot(
    square_metrics["cores"],
    square_metrics["memband_mbs"],
    marker="o",
    linewidth=2,
    label="Parallel (3D)",
)
ax3.plot(
    sheet_metrics["cores"],
    sheet_metrics["memband_mbs"],
    marker="s",
    linewidth=2,
    label="Parallel (2D)",
)
ax3.plot(
    sausage_metrics["cores"],
    sausage_metrics["memband_mbs"],
    marker="D",
    linewidth=2,
    label="Parallel (1D)",
)

# 76.8 GB/s per socket; 12 cores per socket.
ax3.plot(
    [min(all_cores), 12, 12, max(all_cores)],
    [76800, 76800, 153600, 153600],
    linestyle="--",
    linewidth=2,
    label="Memory Bandwidth Reference",
)

ax3.set_xlabel("Number of Cores", fontsize=12)
ax3.set_ylabel("Memory Bandwidth [MB/s]", fontsize=12)
ax3.set_title("Estimated Memory Bandwidth", fontsize=13)
ax3.set_xticks(all_cores)
ax3.grid(True, linestyle=":", alpha=0.7)
ax3.legend(fontsize=9)

plt.tight_layout()

scaling_figure = os.path.join(
    figure_directory,
    "scaling_square.png",
)

plt.savefig(
    scaling_figure,
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ---------------------------------------------------------------------
# Figure 2: Compute rate
# ---------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# MLUP/s
ax1.plot(
    square_metrics["cores"],
    square_metrics["mlup"],
    marker="o",
    linewidth=2,
    label="Parallel (3D)",
)
ax1.plot(
    sheet_metrics["cores"],
    sheet_metrics["mlup"],
    marker="s",
    linewidth=2,
    label="Parallel (2D)",
)
ax1.plot(
    sausage_metrics["cores"],
    sausage_metrics["mlup"],
    marker="D",
    linewidth=2,
    label="Parallel (1D)",
)

ax1.set_xlabel("Number of Cores", fontsize=12)
ax1.set_ylabel("Compute Rate [MLUP/s]", fontsize=12)
ax1.set_title("Lattice Update Rate", fontsize=13)
ax1.set_xticks(all_cores)
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend(fontsize=10)


# MFLOP/s
ax2.plot(
    square_metrics["cores"],
    square_metrics["mflops"],
    marker="o",
    linewidth=2,
    label="Parallel (3D)",
)
ax2.plot(
    sheet_metrics["cores"],
    sheet_metrics["mflops"],
    marker="s",
    linewidth=2,
    label="Parallel (2D)",
)
ax2.plot(
    sausage_metrics["cores"],
    sausage_metrics["mflops"],
    marker="D",
    linewidth=2,
    label="Parallel (1D)",
)

ax2.set_xlabel("Number of Cores", fontsize=12)
ax2.set_ylabel("Compute Rate [MFLOP/s]", fontsize=12)
ax2.set_title("Floating-Point Compute Rate", fontsize=13)
ax2.set_xticks(all_cores)
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend(fontsize=10)

fig.tight_layout()

compute_rate_figure = os.path.join(
    figure_directory,
    "compute_rate.png",
)

fig.savefig(
    compute_rate_figure,
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ---------------------------------------------------------------------
# Figure 3: Communication overhead and communication volume
# ---------------------------------------------------------------------
for data in (par3D_data, par2D_data, par1D_data):
    data["comm_pct"] = (
        100 * data["comm_time"] / data["compute_time"]
    )

# The square implementation uses the more descriptive header
# "comm_points_per_iter", while the 1D/2D files use "comm_pts".
def get_comm_points(data):
    if "comm_points_per_iter" in data.columns:
        return data["comm_points_per_iter"]

    if "comm_pts" in data.columns:
        return data["comm_pts"]

    raise ValueError(
        "Dataset is missing both 'comm_points_per_iter' and 'comm_pts'."
    )


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Communication share versus core count
ax1.plot(
    par3D_data["cores"],
    par3D_data["comm_pct"],
    marker="o",
    linewidth=2,
    label="Parallel (3D)",
)
ax1.plot(
    par2D_data["cores"],
    par2D_data["comm_pct"],
    marker="s",
    linewidth=2,
    label="Parallel (2D)",
)
ax1.plot(
    par1D_data["cores"],
    par1D_data["comm_pct"],
    marker="D",
    linewidth=2,
    label="Parallel (1D)",
)

ax1.set_xlabel("Number of Cores", fontsize=12)
ax1.set_ylabel("Communication time [% of compute time]", fontsize=12)
ax1.set_title("Communication Share vs. Core Count", fontsize=13)
ax1.set_xticks(all_cores)
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend(fontsize=10)


# Communication share versus number of values communicated each iteration
ax2.plot(
    get_comm_points(par3D_data),
    par3D_data["comm_pct"],
    marker="o",
    linewidth=2,
    label="Parallel (3D)",
)
ax2.plot(
    get_comm_points(par2D_data),
    par2D_data["comm_pct"],
    marker="s",
    linewidth=2,
    label="Parallel (2D)",
)
ax2.plot(
    get_comm_points(par1D_data),
    par1D_data["comm_pct"],
    marker="D",
    linewidth=2,
    label="Parallel (1D)",
)

ax2.set_xlabel("Communication points per iteration", fontsize=12)
ax2.set_ylabel("Communication time [% of compute time]", fontsize=12)
ax2.set_title("Communication Share vs. Communication Points", fontsize=13)
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend(fontsize=10)

fig.tight_layout()

communication_figure = os.path.join(
    figure_directory,
    "communication.png",
)

fig.savefig(
    communication_figure,
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


print(f"Saved: {scaling_figure}")
print(f"Saved: {compute_rate_figure}")
print(f"Saved: {communication_figure}")

