#!/bin/sh 
#BSUB -J parallel_scaling_sheet[1-6]
#BSUB -q hpcintro
#BSUB -W 00:15
#BSUB -n 48
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=10GB]"

#BSUB -o Jacobs_God_Code/Outputs/par_scale_%J_%I.out 
#BSUB -e Jacobs_God_Code/Errors/par_scale_%J_%I.err

module load matplotlib/3.10.6-numpy-2.3.1-python-3.12.11
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8

N_cores=(28 32 36 40 44 48)
N_iters=(270 300 330 342 366 408)
N_int=1000

INDEX=$(($LSB_JOBINDEX - 1))
CURRENT_N_CORES=${N_cores[$INDEX]}
CURRENT_N_ITERS=${N_iters[$INDEX]}

cd /zhome/aa/7/168046/Desktop/MandelbrotLargeScaleModeling/Project2

# Write to a separate file per job to avoid concurrent write collisions
OUTFILE="Jacobs_God_Code/Results/par_scale_sheet_2node_${CURRENT_N_CORES}.csv"

echo "Running with cores = $CURRENT_N_CORES for $CURRENT_N_ITERS iterations..."
DX=$(awk -v n=$N_int 'BEGIN { printf "%.16f", 2.0 / (n + 1) }')

# Balance across 2 sockets (1 node) for <=24 cores, or 4 sockets (2 nodes) for >24 cores
if [ "$CURRENT_N_CORES" -le 24 ]; then
    PPR=$((CURRENT_N_CORES / 2))
else
    PPR=$((CURRENT_N_CORES / 4))
fi

# Pass -1 for max_err so it won't stop early due to convergence
OUTPUT=$(mpirun -np $CURRENT_N_CORES --report-bindings python3 -m CombinedCode_updated.poisson_solver_par_sheet $N_int $CURRENT_N_ITERS -1)

# Parse problem & decomposition
DECOMP=$(echo "$OUTPUT" | grep -m 1 "Problem & Decomposition" | awk -F': ' '{print $2}' | tr -d ')')
INTERFACE_AREA=$(echo "$OUTPUT" | grep -m 1 "Internal interface area:" | awk '{print $4}' | tr -d ',')
COMM_POINTS=$(echo "$OUTPUT" | grep -m 1 "Communication volume/iter:" | awk '{print $3}' | tr -d ',')

# Parse timing (Global Max / Min across ranks)
TOT_TIME_MAX=$(echo "$OUTPUT" | grep -m 1 "Total wall time:" | awk '{print $4}')
TOT_TIME_MIN=$(echo "$OUTPUT" | grep -m 1 "Total wall time:" | awk '{print $6}')

OVERHEAD_MAX=$(echo "$OUTPUT" | grep -m 1 "Setup / overhead time:" | awk '{print $5}')
OVERHEAD_MIN=$(echo "$OUTPUT" | grep -m 1 "Setup / overhead time:" | awk '{print $7}')

LOOP_TIME_MAX=$(echo "$OUTPUT" | grep -m 1 "Solver loop wall time:" | awk '{print $5}')
LOOP_TIME_MIN=$(echo "$OUTPUT" | grep -m 1 "Solver loop wall time:" | awk '{print $7}')

COMP_TIME_MAX=$(echo "$OUTPUT" | grep -m 1 "Compute (stencil+diff):" | awk '{print $4}')
COMP_TIME_MIN=$(echo "$OUTPUT" | grep -m 1 "Compute (stencil+diff):" | awk '{print $6}')

COMM_TIME_MAX=$(echo "$OUTPUT" | grep -m 1 "Communication (MPI):" | awk '{print $4}')
COMM_TIME_MIN=$(echo "$OUTPUT" | grep -m 1 "Communication (MPI):" | awk '{print $6}')

ITER_PER_S=$(echo "$OUTPUT" | grep -m 1 "Iteration rate (at max):" | awk '{print $5}' | tr -d ',')

# Parse convergence
IT=$(echo "$OUTPUT" | grep -m 1 "Convergence (it =" | awk '{print $4}' | tr -d '),')
STEADY_ERROR=$(echo "$OUTPUT" | grep -m 1 "Steady-state error:" | awk '{print $3}')
ERROR=$(echo "$OUTPUT" | grep -m 1 "True final error:" | awk '{print $4}')

# Parse performance (End-to-End vs Compute-Only)
SINGLE_GRID_KB=$(echo "$OUTPUT" | grep -m 1 "Performance (1 Grid:" | awk '{print $4}' | tr -d ',')
TOTAL_MEM_KB=$(echo "$OUTPUT" | grep -m 1 "Performance (1 Grid:" | awk '{print $9}' | tr -d ',')

E2E_MLUP=$(echo "$OUTPUT" | grep -m 1 "Throughput (MLUP/s):" | awk '{print $3}')
COMP_MLUP=$(echo "$OUTPUT" | grep -m 1 "Throughput (MLUP/s):" | awk '{print $4}')

E2E_MEMBAND=$(echo "$OUTPUT" | grep -m 1 "Memory bandwidth (MB/s):" | awk '{print $4}')
COMP_MEMBAND=$(echo "$OUTPUT" | grep -m 1 "Memory bandwidth (MB/s):" | awk '{print $5}')

E2E_MFLOPS=$(echo "$OUTPUT" | grep -m 1 "Compute rate (MFLOP/s):" | awk '{print $4}')
COMP_MFLOPS=$(echo "$OUTPUT" | grep -m 1 "Compute rate (MFLOP/s):" | awk '{print $5}')

JOB_SPEC="${LSB_JOBID}[${LSB_JOBINDEX}]"
MAX_MEM=$(
    LSB_UNIT_FOR_JOBS_DISPLAY=M \
    bjobs -noheader -o max_mem "$JOB_SPEC" 2>/dev/null \
    | grep -oE '[0-9]+([.][0-9]+)?' \
    | head -1
)
if [ -z "$MAX_MEM" ]; then
    MAX_MEM="nan"
fi

# Unified CSV header & row across all scaling scripts
HEADER="cores,decomp,N_int,dx,interface_area,comm_points_per_iter,true_error,steady_error,it,total_time_max,total_time_min,overhead_max,overhead_min,loop_time_max,loop_time_min,compute_time_max,compute_time_min,comm_time_max,comm_time_min,iter_per_s,single_grid_kb,total_mem_kb,e2e_mlup,comp_mlup,e2e_memband_mbs,comp_memband_mbs,e2e_mflops,comp_mflops,max_mem_mb"
echo "$HEADER" > "$OUTFILE"
echo "$CURRENT_N_CORES,$DECOMP,$N_int,$DX,$INTERFACE_AREA,$COMM_POINTS,$ERROR,$STEADY_ERROR,$IT,$TOT_TIME_MAX,$TOT_TIME_MIN,$OVERHEAD_MAX,$OVERHEAD_MIN,$LOOP_TIME_MAX,$LOOP_TIME_MIN,$COMP_TIME_MAX,$COMP_TIME_MIN,$COMM_TIME_MAX,$COMM_TIME_MIN,$ITER_PER_S,$SINGLE_GRID_KB,$TOTAL_MEM_KB,$E2E_MLUP,$COMP_MLUP,$E2E_MEMBAND,$COMP_MEMBAND,$E2E_MFLOPS,$COMP_MFLOPS,$MAX_MEM" >> "$OUTFILE"
