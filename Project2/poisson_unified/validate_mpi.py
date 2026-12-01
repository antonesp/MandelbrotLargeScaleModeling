#!/usr/bin/env python3
"""Run small REAL MPI regressions on a machine with mpi4py and an MPI launcher.

Unlike tests/fake_mpi.py, this launches separate MPI processes. Full solutions,
steady errors, final errors, iteration counts and schemas are compared against
an independent serial reference. Small-grid timings are NOT scaling results.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import os
import numpy as np
from experiment_config import ENTRY_POINTS
from benchmark_reporting import CSV_FIELDS, TIME_NAMES

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('poisson_independent_reference', ROOT/'tests/reference.py')
reference_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_module)
reference = reference_module.reference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mpiexec', default=os.environ.get('MPIEXEC','mpirun'))
    parser.add_argument('--mpi-args', default='', help='Extra launcher flags as one quoted string')
    parser.add_argument('--ranks', default='1,2,4,8')
    parser.add_argument('--implementations', default=','.join(ENTRY_POINTS))
    parser.add_argument('--n-int', type=int, default=11)
    parser.add_argument('--iterations', type=int, default=7)
    parser.add_argument('--tolerance', type=float, default=-1.)
    parser.add_argument('--timeout', type=int, default=120)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'validation/real_mpi')
    args=parser.parse_args(argv)
    launcher=shlex.split(args.mpiexec)
    if not launcher or not shutil.which(launcher[0]):
        parser.error('MPI launcher is not available; load the cluster MPI environment first')
    ranks=[int(value) for value in args.ranks.split(',')]
    implementations=args.implementations.split(',')
    if any(impl not in ENTRY_POINTS for impl in implementations):
        parser.error('Unknown implementation')
    if min(ranks)<1 or args.n_int<max(ranks) or args.iterations<1:
        parser.error('Use positive ranks/iterations, with n-int >= max(ranks) for 1D partitions')
    args.output_dir=args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    ref,it,steady,true=reference(args.n_int,args.iterations,args.tolerance)
    outcomes=[]
    for p in ranks:
        for impl in implementations:
            prefix=args.output_dir/f'{impl}_p{p}_n{args.n_int}_it{args.iterations}'
            command=launcher+shlex.split(args.mpi_args)+[
                '-np',str(p),sys.executable,str(ROOT/ENTRY_POINTS[impl]),
                '--n-int',str(args.n_int),'--maxiter',str(args.iterations),
                '--tolerance',str(args.tolerance),'--experiment','validation',
                '--csv',str(prefix.with_suffix('.csv')),'--json',str(prefix.with_suffix('.json')),
                '--solution-npz',str(prefix.with_suffix('.npz')),
            ]
            completed=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=args.timeout)
            prefix.with_suffix('.log').write_text(completed.stdout+'\n'+completed.stderr)
            if completed.returncode:
                raise RuntimeError(f'{impl} at {p} ranks failed; see {prefix.with_suffix(".log")}')
            r=json.loads(prefix.with_suffix('.json').read_text())
            with np.load(prefix.with_suffix('.npz')) as archive:
                solution=archive['phi']
            np.testing.assert_allclose(solution,ref,rtol=3e-12,atol=3e-14)
            np.testing.assert_allclose([r['steady_error'],r['true_error']],[steady,true],rtol=3e-11,atol=3e-14)
            assert r['iterations']==it and r['cores']==p and r['n_int']==args.n_int
            assert set(r)==set(CSV_FIELDS)
            dims=[r['proc_x'],r['proc_y'],r['proc_z']]
            assert np.prod(dims)==p
            assert r['internal_interface_area']==sum(d-1 for d in dims)*args.n_int**2
            assert r['comm_points_per_iter']==2*r['internal_interface_area']
            assert all(0<=r[k+'_min']<=r[k+'_max'] for k in TIME_NAMES)
            assert r['compute_time_max']<=r['loop_time_max']
            assert r['comm_time_max']<=r['loop_time_max']
            outcomes.append({'implementation':impl,'ranks':p,'status':'passed',
                             'max_absolute_solution_difference':float(np.max(np.abs(solution-ref)))})
            print(f'PASS {impl}: {p} ranks, {it} iterations',flush=True)
    (args.output_dir/'validation_report.json').write_text(json.dumps(outcomes,indent=2)+'\n')
    print(f'{len(outcomes)} real MPI comparisons passed.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
