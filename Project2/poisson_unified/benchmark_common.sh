#!/usr/bin/env bash
# Sourced by every batch wrapper. Requires Bash, not /bin/sh.
set -Eeuo pipefail

benchmark_run() {
    local default_impls=$1 profile=$2 placement=$3 reserved_slots=$4
    local index=${LSB_JOBINDEX:-${BENCH_INDEX:-1}}
    local repeats=${BENCH_REPEATS:-1}
    local python_bin=${PYTHON_BIN:-python3} mpi_bin=${MPIEXEC:-mpirun}
    local root=${PROJECT_ROOT:?Set PROJECT_ROOT to the directory containing benchmark_common.sh}
    local dry=${BENCH_DRY_RUN:-0}
    local -a config_args impls mpi_extra=() mapping=()
    [[ "$index" =~ ^[1-9][0-9]*$ && "$repeats" =~ ^[1-9][0-9]*$ ]] || {
        echo 'Array index and BENCH_REPEATS must be positive integers' >&2; return 2;
    }
    cd "$root"
    if [[ "$dry" != 1 ]]; then
        source "$root/benchmark_environment.sh"
        benchmark_environment
    fi
    config_args=(--profile "$profile" --index "$index" --format tsv)
    [[ -z "${BENCH_N_INT:-}" ]] || config_args+=(--n-int "$BENCH_N_INT")
    [[ -z "${BENCH_ITERATIONS:-}" ]] || config_args+=(--iterations "$BENCH_ITERATIONS")
    local config experiment cores n_int iterations tolerance
    # Command substitution (not process substitution) propagates config failures.
    config=$("$python_bin" "$root/experiment_config.py" "${config_args[@]}")
    IFS=$'\t' read -r experiment cores n_int iterations tolerance <<< "$config"
    local allocated=${LSB_DJOB_NUMPROC:-$reserved_slots}
    [[ "$allocated" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid allocated slot count' >&2; return 2; }
    (( cores <= allocated )) || { echo "Need $cores ranks but only $allocated slots allocated" >&2; return 2; }
    local map_by
    case "$placement" in
        packed) map_by=slot ;;
        spread)
            # Original spread design: two nodes, two packages per node.
            (( allocated >= 48 && cores % 4 == 0 )) || {
                echo 'Spread profile requires 48 allocated slots and ranks divisible by four' >&2; return 2;
            }
            map_by="ppr:$((cores / 4)):package"
            ;;
        *) echo "Unknown placement: $placement" >&2; return 2 ;;
    esac
    mapping=(--map-by "$map_by" --rank-by fill --bind-to core --report-bindings)
    [[ -z "${MPI_EXTRA_ARGS:-}" ]] || read -r -a mpi_extra <<< "$MPI_EXTRA_ARGS"
    local extra
    for extra in "${mpi_extra[@]}"; do
        case "$extra" in
            -n|-np|--np|--n|-c|--map-by|--map-by=*|--bind-to|--bind-to=*|--rank-by|--rank-by=*)
                echo "MPI_EXTRA_ARGS must not override rank count or placement: $extra" >&2
                return 2
                ;;
        esac
    done
    read -r -a impls <<< "${BENCH_IMPLEMENTATIONS:-$default_impls}"
    ((${#impls[@]} > 0)) || { echo 'No implementations selected' >&2; return 2; }
    local impl entry repeat run_dir run_id result_root
    export BENCH_PROFILE="$profile" BENCH_PLACEMENT="$placement"
    export BENCH_MPI_MAP_BY="$map_by" BENCH_MPI_BIND_TO=core
    for impl in "${impls[@]}"; do
        case "$impl" in
            par1D) entry=par1D.py ;;
            sheet) entry=poisson_solver_par_sheet.py ;;
            par2D) entry=par2D.py ;;
            par2D_numba) entry=par2D_numba.py ;;
            square) entry=par_imp_square.py ;;
            template) entry=Timing_Template.py ;;
            *) echo "Unknown implementation: $impl" >&2; return 2 ;;
        esac
        [[ -r "$root/$entry" ]] || { echo "Missing entry point: $root/$entry" >&2; return 2; }
        if [[ "$dry" != 1 ]]; then
            "$python_bin" -c 'import numpy; from mpi4py import MPI'
            if [[ "$impl" == par2D_numba ]]; then
                "$python_bin" -c 'import numba' || {
                    echo 'Numba is missing from the shared environment. Configure BENCH_ENV_SETUP for ALL implementations.' >&2
                    return 2
                }
            fi
        fi
        for ((repeat=1; repeat<=repeats; repeat++)); do
            printf 'PLAN impl=%s experiment=%s profile=%s placement=%s ranks=%s n_int=%s iterations=%s tolerance=%s repeat=%s\n' \
                "$impl" "$experiment" "$profile" "$placement" "$cores" "$n_int" "$iterations" "$tolerance" "$repeat"
            local -a command=("$mpi_bin" -np "$cores" "${mapping[@]}" "${mpi_extra[@]}"
                "$python_bin" "$root/$entry" --n-int "$n_int" --maxiter "$iterations"
                --tolerance "$tolerance" --experiment "$experiment")
            if [[ "$dry" == 1 ]]; then
                printf 'COMMAND'; printf ' %q' "${command[@]}"; printf '\n'
                continue
            fi
            result_root=${RESULTS_DIR:-$root/Results}
            mkdir -p "$result_root/$experiment/$placement/$impl"
            # Unique directory per invocation, array element, solver and repeat.
            run_dir=$(mktemp -d "$result_root/$experiment/$placement/$impl/job${LSB_JOBID:-local}_idx${index}_p${cores}_n${n_int}_it${iterations}_r${repeat}_XXXXXX")
            run_id=${run_dir##*/}
            export BENCH_REPEAT="$repeat" BENCH_RUN_ID="$run_id"
            command+=(--csv "$run_dir/result.csv" --json "$run_dir/result.json")
            printf 'COMMAND'; printf ' %q' "${command[@]}"; printf '\n'
            # pipefail ensures MPI failures cannot masquerade as valid results.
            "${command[@]}" 2>&1 | tee "$run_dir/run.log"
            [[ -s "$run_dir/result.csv" && -s "$run_dir/result.json" ]] || {
                echo "Solver did not produce both structured result files: $run_dir" >&2; return 1;
            }
            "$python_bin" "$root/validate_result.py" "$run_dir/result.json" \
                --implementation "$impl" --cores "$cores" --n-int "$n_int" --iterations "$iterations"
            printf 'Saved results: %s\n' "$run_dir"
        done
    done
}
