import csv
import shutil
from pathlib import Path


CSV_FILE = Path("Anton/Results/par_scale_square.csv")

CORRECT_HEADER = [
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
    "max_mem_mb",
    "comm_points_per_iter",
    "total_time",
]


def fix_csv_header(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Could not find: {path}")

    with path.open("r", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        raise ValueError(f"{path} is empty")

    old_header = [x.strip() for x in rows[0]]
    data_rows = rows[1:]

    if not data_rows:
        raise ValueError(f"{path} contains a header but no data rows")

    # Verify that every data row matches the current 17-column format.
    bad_rows = [
        i + 2
        for i, row in enumerate(data_rows)
        if len(row) != len(CORRECT_HEADER)
    ]

    if bad_rows:
        raise ValueError(
            f"Cannot safely repair {path}: expected "
            f"{len(CORRECT_HEADER)} values per data row, but rows "
            f"{bad_rows} have a different length."
        )

    if old_header == CORRECT_HEADER:
        print(f"{path} already has the correct header.")
        return

    print(f"Current header has {len(old_header)} columns.")
    print(f"Data rows have {len(data_rows[0])} values.")
    print(f"Replacing header with {len(CORRECT_HEADER)} columns.")

    # Keep one backup of the original combined CSV.
    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CORRECT_HEADER)
        writer.writerows(data_rows)

    print(f"Fixed:  {path}")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    fix_csv_header(CSV_FILE)
