#!/bin/bash
#BSUB -J compare_spread[1-12]
#BSUB -q hpcintro
#BSUB -W 01:00
#BSUB -n 48
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=10GB]"
#BSUB -o compare_spread_%J_%I.out
#BSUB -e compare_spread_%J_%I.err

# Shared profile: strong_small_medium; rank list: 4 8 12 16 20 24 28 32 36 40 44 48.
# Submit from the delivered benchmark directory, or export PROJECT_ROOT.
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${LS_SUBCWD:-$PWD}}"
if [[ ! -r "$PROJECT_ROOT/benchmark_common.sh" ]]; then
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    if [[ -r "$SCRIPT_DIR/benchmark_common.sh" ]]; then
        PROJECT_ROOT="$SCRIPT_DIR"
    else
        echo 'Set PROJECT_ROOT to the directory containing benchmark_common.sh' >&2
        exit 2
    fi
fi
PROJECT_ROOT="$(cd -- "$PROJECT_ROOT" && pwd)"
export PROJECT_ROOT
source "$PROJECT_ROOT/benchmark_common.sh"
benchmark_run "par1D sheet par2D par2D_numba square" "strong_small_medium" "spread" 48
