#!/bin/sh 
#BSUB -J par_scale_saus_numba
#BSUB -q hpcintro
#BSUB -W 00:05
#BSUB -n 24
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=10GB]"

#BSUB -o Mads/Output/par2D_numba_%J_%I.out 
#BSUB -e Mads/Errors/par2D_numba_%J_%I.err

module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
module load matplotlib/3.10.6-numpy-2.3.1-python-3.12.11
source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd /zhome/e1/d/168534/Desktop/MandelbrotLargeScaleModeling/Project2

# Pass -1 for max_err so it won't stop early due to convergence
mpirun -np 24 python3 -m Mads.src.par2D_numba 1000 20
