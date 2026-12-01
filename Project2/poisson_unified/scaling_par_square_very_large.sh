#!/bin/bash
#BSUB -J scaling_par_square_very_large[1-6]
#BSUB -q hpcintro
#BSUB -W 00:15
#BSUB -n 72
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=1GB]"
#BSUB -o scaling_par_square_very_large_%J_%I.out
#BSUB -e scaling_par_square_very_large_%J_%I.err

# Shared profile: strong_large; rank list: 52 56 60 64 68 72.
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
benchmark_run "square" "strong_large" "packed" 72
