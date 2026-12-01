#!/bin/sh 
#BSUB -J parallel_scaling_sheet_precision[1-24]
#BSUB -q hpcintro
#BSUB -W 00:15
#BSUB -n 48
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=10GB]"

#BSUB -o Jacobs_God_Code/Outputs/par_scale_precicion_%J_%I.out 
#BSUB -e Jacobs_God_Code/Errors/par_scale_precicion_%J_%I.err

module load matplotlib/3.10.6-numpy-2.3.1-python-3.12.11
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8

N_cores=(4 9 10 11 12 13 14 15 18 22 23 24 25 26 30 34 35 36 37 38 42 46 47 48)
N_iters=(60 114 120 126 132 144 144 167 180 234 246 252 264 270 312 354 366 372 390 390 438 468 474 486 )
N_int=1000

INDEX=$(($LSB_JOBINDEX - 1))
CURRENT_N_CORES=${N_cores[$INDEX]}
CURRENT_N_ITERS=${N_iters[$INDEX]}

cd /zhome/aa/7/168046/Desktop/MandelbrotLargeScaleModeling/Project2

# Write to a separate file per job to avoid concurrent write collisions
OUTFILE="Jacobs_God_Code/Results/par_scale_sheet_final_precicion_${CURRENT_N_CORES}.csv"

echo "Running with cores = $CURRENT_N_CORES for $CURRENT_N_ITERS iterations..."
DX=$(awk -v n=$N_int 'BEGIN { printf "%.16f", 2.0 / (n + 1) }')

# Balance across 2 sockets (1 node) for <=24 cores, or 4 sockets (2 nodes) for >24 cores
if [ "$CURRENT_N_CORES" -le 24 ]; then
    PPR=$((CURRENT_N_CORES / 2))
else
    PPR=$((CURRENT_N_CORES / 4))
fi

# Pass -1 for max_err so it won't stop early due to convergence
OUTPUT=$(mpirun -np $CURRENT_N_CORES --report-bindings python3 -m Jacobs_God_Code.poisson_solver_par_sheet $N_int $CURRENT_N_ITERS -1)

# Parse problem info
INTERFACE_AREA=$(echo "$OUTPUT" | grep -m 1 "Internal interface area:" | awk '{print $4}')
COMM_POINTS=$(echo "$OUTPUT" | grep -m 1 "Communication points/iter:" | awk '{print $3}')

# Parse timing
TIME=$(echo "$OUTPUT" | grep -m 1 "Compute time:" | awk '{print $3}')
GRIDs=$(echo "$OUTPUT" | grep -m 1 "Compute time:" | awk '{print $5}' | tr -d '(,')
OVERHEAD=$(echo "$OUTPUT" | grep -m 1 "Overhead time:" | awk '{print $3}')
COMM_TIME=$(echo "$OUTPUT" | grep -m 1 "Communication time:" | awk '{print $3}')

# Parse convergence
IT=$(echo "$OUTPUT" | grep -m 1 "Convergence (it =" | awk '{print $4}' | tr -d '),')
STEADY_ERROR=$(echo "$OUTPUT" | grep -m 1 "Steady-state error:" | awk '{print $3}')
ERROR=$(echo "$OUTPUT" | grep -m 1 "True final error:" | awk '{print $4}')

# Parse performance
GRID_KB=$(echo "$OUTPUT" | grep -m 1 "Performance (Grid:" | awk '{print $3}' | tr -d ',')
MLUP=$(echo "$OUTPUT" | grep -m 1 "Throughput:" | awk '{print $2}')
MEMBAND=$(echo "$OUTPUT" | grep -m 1 "Memory bandwidth:" | awk '{print $3}')
MFLOPS=$(echo "$OUTPUT" | grep -m 1 "Compute rate:" | awk '{print $3}')

# Columns: cores,N_int,dx,interface_area,comm_points,true_error,steady_error,it,compute_time,overhead_time,comm_time,iter_per_s,grid_kb,mlup,memband_mbs,mflops
echo "$CURRENT_N_CORES,$N_int,$DX,$INTERFACE_AREA,$COMM_POINTS,$ERROR,$STEADY_ERROR,$IT,$TIME,$OVERHEAD,$COMM_TIME,$GRIDs,$GRID_KB,$MLUP,$MEMBAND,$MFLOPS" > "$OUTFILE"