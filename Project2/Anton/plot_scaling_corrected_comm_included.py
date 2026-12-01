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

figure_directory = os.path.join("Anton/Results/Figures", "corrected_comm_included")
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
    """
    Reconstruct consistent performance metrics from raw timing data.

    The stored 1D/2D MLUP values use band_time and therefore exclude
    communication. For a fair comparison, use the full iterative runtime:

        MLUP/s = N_int^3 * it / (compute_time * 1e6)
    """
    data = data.copy()

    data["mlup_corrected"] = (
        data["N_int"]**3
        * data["it"]
        / (data["compute_time"] * 1e6)
    )

    data["memband_corrected"] = (
        data["mlup_corrected"] * 240
    )

    data["mflops_corrected"] = (
        data["N_int"]**3
        * data["it"]
        * 9
        / (data["compute_time"] * 1e6)
    )

    seq_cores = float(seq_data["cores"])

    if {"N_int", "it", "compute_time"}.issubset(seq_data.index):
        seq_mlup = (
            float(seq_data["N_int"])**3
            * float(seq_data["it"])
            / (float(seq_data["compute_time"]) * 1e6)
        )
        seq_mflops = (
            float(seq_data["N_int"])**3
            * float(seq_data["it"])
            * 9
            / (float(seq_data["compute_time"]) * 1e6)
        )
    else:
        seq_mlup = float(seq_data["mlup"])
        seq_mflops = float(seq_data["mflops"])

    seq_mem_bw = seq_mlup * 240

    baseline = pd.DataFrame(
        {
            "cores": [seq_cores],
            "mlup_corrected": [seq_mlup],
            "memband_corrected": [seq_mem_bw],
            "mflops_corrected": [seq_mflops],
        }
    )

    combined = pd.concat(
        [
            baseline,
            data[
                [
                    "cores",
                    "mlup_corrected",
                    "memband_corrected",
                    "mflops_corrected",
                ]
            ],
        ],
        ignore_index=True,
    )

    combined = combined.sort_values("cores").reset_index(drop=True)

    combined["speedup"] = combined["mlup_corrected"] / seq_mlup
    combined["efficiency"] = combined["speedup"] / combined["cores"]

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
fig, ax1 = plt.subplots(figsize=(7, 5))

# Strong scaling
ax1.plot(
    square_metrics["cores"],
    square_metrics["speedup"],
    marker="o",
    linewidth=2,
    label="3D",
)
ax1.plot(
    sheet_metrics["cores"],
    sheet_metrics["speedup"],
    marker="s",
    linewidth=2,
    label="2D",
)
ax1.plot(
    sausage_metrics["cores"],
    sausage_metrics["speedup"],
    marker="D",
    linewidth=2,
    label="1D",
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

plt.tight_layout()
scaling_figure = os.path.join(
    figure_directory,
    "scaling_square_corrected.png",
)
plt.savefig(scaling_figure, dpi=300, bbox_inches="tight")
plt.close()

# Parallel efficiency
fig, ax2 = plt.subplots(figsize=(7, 5))
ax2.plot(
    square_metrics["cores"],
    square_metrics["efficiency"],
    marker="o",
    linewidth=2,
    label="3D",
)
ax2.plot(
    sheet_metrics["cores"],
    sheet_metrics["efficiency"],
    marker="s",
    linewidth=2,
    label="2D",
)
ax2.plot(
    sausage_metrics["cores"],
    sausage_metrics["efficiency"],
    marker="D",
    linewidth=2,
    label="1D",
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

plt.tight_layout()
efficiency_figure = os.path.join(
    figure_directory,
    "efficiency_square_corrected.png",
)
plt.savefig(efficiency_figure, dpi=300, bbox_inches="tight")
plt.close()

# Memory bandwidth
fig, ax3 = plt.subplots(figsize=(7, 5))
ax3.plot(
    square_metrics["cores"],
    square_metrics["memband_corrected"],
    marker="o",
    linewidth=2,
    label="3D",
)
ax3.plot(
    sheet_metrics["cores"],
    sheet_metrics["memband_corrected"],
    marker="s",
    linewidth=2,
    label="2D",
)
ax3.plot(
    sausage_metrics["cores"],
    sausage_metrics["memband_corrected"],
    marker="D",
    linewidth=2,
    label="1D",
)

# Theoretical memory-bandwidth reference:
# 76.8 GB/s per 12-core socket.
max_core = int(max(all_cores))
bw_x = [min(all_cores)]
bw_y = [76800]

current_bw = 76800
for boundary in range(12, max_core + 12, 12):
    if boundary >= min(all_cores):
        bw_x.extend([boundary, boundary])
        bw_y.extend([current_bw, current_bw + 76800])
        current_bw += 76800

if bw_x[-1] < max_core:
    bw_x.append(max_core)
    bw_y.append(current_bw)

bw_y[-1] = bw_y[-2]

ax3.plot(
    bw_x,
    bw_y,
    linestyle="--",
    linewidth=2,
    label="Theoretical Memory Bandwidth",
)

ax3.set_xlabel("Number of Cores", fontsize=12)
ax3.set_ylabel("Memory Bandwidth [MB/s]", fontsize=12)
ax3.set_title("Estimated Memory Bandwidth (Corrected MLUP)", fontsize=13)
ax3.set_xticks(all_cores)
ax3.grid(True, linestyle=":", alpha=0.7)
ax3.legend(fontsize=9)

plt.tight_layout()
bandwidth_figure = os.path.join(
    figure_directory,
    "memory_bandwidth_square_corrected.png",
)
plt.savefig(bandwidth_figure, dpi=300, bbox_inches="tight")
plt.close()


# ---------------------------------------------------------------------
# Figure 2: Lattice update rate
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))

plt.plot(
    square_metrics["cores"],
    square_metrics["mlup_corrected"],
    marker="o",
    linewidth=2,
    label="3D",
)
plt.plot(
    sheet_metrics["cores"],
    sheet_metrics["mlup_corrected"],
    marker="s",
    linewidth=2,
    label="2D",
)
plt.plot(
    sausage_metrics["cores"],
    sausage_metrics["mlup_corrected"],
    marker="D",
    linewidth=2,
    label="1D",
)

plt.xlabel("Number of Cores", fontsize=12)
plt.ylabel("Lattice Update Rate [MLUP/s]", fontsize=12)
plt.title("Lattice Update Rate", fontsize=13)
plt.xticks(all_cores)
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend(fontsize=10)
plt.tight_layout()

compute_rate_figure = os.path.join(
    figure_directory,
    "compute_rate_corrected.png",
)

plt.savefig(
    compute_rate_figure,
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ---------------------------------------------------------------------
# Communication metrics
# ---------------------------------------------------------------------
def get_comm_points(data):
    """
    Return the number of floating-point values communicated per iteration.

    The 3D results use 'comm_points_per_iter', while the 1D/2D results use
    'comm_pts'.
    """
    if "comm_points_per_iter" in data.columns:
        return data["comm_points_per_iter"]

    if "comm_pts" in data.columns:
        return data["comm_pts"]

    raise ValueError(
        "Dataset is missing both 'comm_points_per_iter' and 'comm_pts'."
    )


# ---------------------------------------------------------------------
# Figure 3: Communication share vs. core count
# ---------------------------------------------------------------------
for data in (par3D_data, par2D_data, par1D_data):
    data["comm_pct"] = (
        100
        * data["comm_time"]
        / data["compute_time"]
    )

    # Total communicated values divided by measured communication time.
    # get_comm_points(data) is values/iteration, so multiply by iteration count.
    data["comm_values_per_s"] = (
        get_comm_points(data)
        * data["it"]
        / data["comm_time"]
    )

    # Report in millions of floating-point values per second for readability.
    data["comm_mvalues_per_s"] = (
        data["comm_values_per_s"]
        / 1e6
    )

plt.figure(figsize=(8, 5))

plt.plot(
    par3D_data["cores"],
    par3D_data["comm_pct"],
    marker="o",
    linewidth=2,
    label="3D",
)
plt.plot(
    par2D_data["cores"],
    par2D_data["comm_pct"],
    marker="s",
    linewidth=2,
    label="2D",
)
plt.plot(
    par1D_data["cores"],
    par1D_data["comm_pct"],
    marker="D",
    linewidth=2,
    label="1D",
)

plt.xlabel("Number of Cores", fontsize=12)
plt.ylabel("Communication time [% of compute time]", fontsize=12)
plt.title("Communication Share vs. Core Count", fontsize=13)
plt.xticks(all_cores)
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend(fontsize=10)
plt.tight_layout()

communication_figure = os.path.join(
    figure_directory,
    "communication_corrected.png",
)

plt.savefig(
    communication_figure,
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ---------------------------------------------------------------------
# Figure 4: Communication rate
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))

plt.plot(
    par3D_data["cores"],
    par3D_data["comm_mvalues_per_s"],
    marker="o",
    linewidth=2,
    label="3D",
)
plt.plot(
    par2D_data["cores"],
    par2D_data["comm_mvalues_per_s"],
    marker="s",
    linewidth=2,
    label="2D",
)
plt.plot(
    par1D_data["cores"],
    par1D_data["comm_mvalues_per_s"],
    marker="D",
    linewidth=2,
    label="1D",
)

plt.xlabel("Number of Cores", fontsize=12)
plt.ylabel("Communication Rate [million values/s]", fontsize=12)
plt.title("Floating-Point Values Communicated per Second", fontsize=13)
plt.xticks(all_cores)
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend(fontsize=10)
plt.tight_layout()

communication_rate_figure = os.path.join(
    figure_directory,
    "communication_rate_corrected.png",
)

plt.savefig(
    communication_rate_figure,
    dpi=300,
    bbox_inches="tight",
)
plt.close()



# ---------------------------------------------------------------------
# Figure 5: Incremental MLUP gain
# ---------------------------------------------------------------------
def add_mlup_gain(metrics):
    """Gain in corrected MLUP/s relative to the previous measured core count."""
    metrics = metrics.copy()
    metrics["mlup_gain"] = metrics["mlup_corrected"].diff()
    return metrics


square_gain = add_mlup_gain(square_metrics)
sheet_gain = add_mlup_gain(sheet_metrics)
sausage_gain = add_mlup_gain(sausage_metrics)

plt.figure(figsize=(8, 5))

plt.plot(
    square_gain["cores"],
    square_gain["mlup_gain"],
    marker="o",
    linewidth=2,
    label="3D",
)
plt.plot(
    sheet_gain["cores"],
    sheet_gain["mlup_gain"],
    marker="s",
    linewidth=2,
    label="2D",
)
plt.plot(
    sausage_gain["cores"],
    sausage_gain["mlup_gain"],
    marker="D",
    linewidth=2,
    label="1D",
)

# Mark the end of each 12-core socket.
for socket_boundary in range(12, int(max(all_cores)) + 1, 12):
    plt.axvline(
        socket_boundary,
        linestyle="--",
        linewidth=1,
        alpha=0.6,
    )

plt.axhline(0, linewidth=1)

plt.xlabel("Number of Cores", fontsize=12)
plt.ylabel("MLUP/s Gain from Previous Measurement", fontsize=12)
plt.title("Incremental Lattice Update Rate Gain", fontsize=13)
plt.xticks(all_cores)
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend(fontsize=10)
plt.tight_layout()

mlup_gain_figure = os.path.join(
    figure_directory,
    "mlup_gain_corrected.png",
)

plt.savefig(
    mlup_gain_figure,
    dpi=300,
    bbox_inches="tight",
)
plt.close()

print(f"Saved: {scaling_figure}")
print(f"Saved: {efficiency_figure}")
print(f"Saved: {bandwidth_figure}")
print(f"Saved: {compute_rate_figure}")
print(f"Saved: {communication_figure}")
print(f"Saved: {communication_rate_figure}")
print(f"Saved: {mlup_gain_figure}")

