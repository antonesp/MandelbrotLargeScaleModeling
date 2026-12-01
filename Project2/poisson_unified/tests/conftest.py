"""Use a clearly labelled transport simulator; cluster tests use real MPI."""
import os
import sys
from pathlib import Path
os.environ['NUMBA_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fake_mpi import make_module
# Isolated to pytest. Production code always requires mpi4py.
sys.modules['mpi4py'] = make_module()
