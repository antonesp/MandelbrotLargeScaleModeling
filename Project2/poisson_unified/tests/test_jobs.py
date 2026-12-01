import json
import os
from pathlib import Path
import re
import subprocess
import sys
import pytest
from experiment_config import PROFILES, IMPLEMENTATIONS, resolve, STRONG_ITERATIONS, WEAK_N_INT

ROOT=Path(__file__).resolve().parents[1]
JOBS=json.loads((ROOT/'validation/job_manifest.json').read_text())


def run_job(name,index=1,**extra):
    env=dict(os.environ,BENCH_DRY_RUN='1',PROJECT_ROOT=str(ROOT),LSB_JOBINDEX=str(index),PYTHON_BIN=sys.executable)
    for name_to_remove in ['LSB_DJOB_NUMPROC','BENCH_N_INT','BENCH_ITERATIONS','BENCH_IMPLEMENTATIONS','BENCH_REPEATS']:
        env.pop(name_to_remove,None)
    env.update(extra)
    return subprocess.run(['bash',str(ROOT/name)],env=env,capture_output=True,text=True)


@pytest.mark.parametrize('name',sorted(JOBS))
def test_every_batch_array_element_uses_shared_workload(name):
    job=JOBS[name]
    text=(ROOT/name).read_text()
    count=len(PROFILES[job['profile']])
    assert f'[1-{count}]' in text
    assert text.startswith('#!/bin/bash\n')
    assert 'N_iters=' not in text and 'grep' not in text and '/zhome/' not in text
    for index in range(1,count+1):
        result=run_job(name,index)
        assert result.returncode==0,result.stderr
        config=resolve(job['profile'],index)
        plans=[line for line in result.stdout.splitlines() if line.startswith('PLAN ')]
        assert len(plans)==len(job['implementations'])
        for impl,plan in zip(job['implementations'],plans):
            fields=dict(part.split('=',1) for part in plan.split()[1:])
            assert fields['impl']==impl
            assert int(fields['ranks'])==config.cores
            assert int(fields['n_int'])==config.n_int
            assert int(fields['iterations'])==config.max_it
            assert float(fields['tolerance'])==-1.
        assert '--bind-to core' in result.stdout
        assert '--maxiter' in result.stdout


@pytest.mark.parametrize('name',sorted(JOBS))
def test_invalid_array_index_is_an_error(name):
    result=run_job(name,len(PROFILES[JOBS[name]['profile']])+1)
    assert result.returncode!=0
    assert not result.stdout.startswith('COMMAND')


def test_shell_syntax_all_files():
    for path in ROOT.glob('*.sh'):
        result=subprocess.run(['bash','-n',str(path)],capture_output=True,text=True)
        assert result.returncode==0, f'{path.name}: {result.stderr}'


def test_complete_comparison_coverage():
    coverage={'strong':{},'weak':{}}
    for job in JOBS.values():
        if set(job['implementations']) != set(IMPLEMENTATIONS):
            continue
        for index in range(1,len(PROFILES[job['profile']])+1):
            config=resolve(job['profile'],index)
            coverage[config.experiment].setdefault(config.cores,set()).update(job['implementations'])
    assert set(coverage['strong'])==set(STRONG_ITERATIONS)
    assert set(coverage['weak'])==set(WEAK_N_INT)
    assert all(impls==set(IMPLEMENTATIONS) for cases in coverage.values() for impls in cases.values())


def test_overrides_are_uniform_and_recorded():
    result=run_job('compare_small.sh',2,BENCH_N_INT='17',BENCH_ITERATIONS='3',BENCH_REPEATS='2')
    assert result.returncode==0,result.stderr
    plans=[line for line in result.stdout.splitlines() if line.startswith('PLAN ')]
    assert len(plans)==10
    assert all('n_int=17 iterations=3' in line for line in plans)
    assert resolve('weak_small',1).max_it == resolve('weak_large',6).max_it == 20


def test_mapping_overrides_are_rejected():
    result=run_job('par2D.sh',MPI_EXTRA_ARGS='--map-by node')
    assert result.returncode!=0
    assert 'must not override' in result.stderr


def test_environment_enforces_one_thread():
    env=dict(os.environ,BENCH_SKIP_MODULES='1',OMP_NUM_THREADS='8',NUMBA_NUM_THREADS='8')
    env.pop('BENCH_ENV_SETUP',None)
    script=f'''source "{ROOT}/benchmark_environment.sh"
benchmark_environment
printf '%s %s %s %s %s %s' "$OMP_NUM_THREADS" "$OPENBLAS_NUM_THREADS" "$MKL_NUM_THREADS" "$NUMEXPR_NUM_THREADS" "$NUMBA_NUM_THREADS" "$VECLIB_MAXIMUM_THREADS"
'''
    result=subprocess.run(['bash','-c',script],env=env,capture_output=True,text=True,check=True)
    assert result.stdout=='1 1 1 1 1 1'


def test_relative_project_root_is_normalized():
    env=dict(os.environ,PROJECT_ROOT='.',BENCH_DRY_RUN='1',LSB_JOBINDEX='1',PYTHON_BIN=sys.executable)
    env.pop('LSB_DJOB_NUMPROC',None)
    result=subprocess.run(['bash','par2D.sh'],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
    assert str(ROOT/'par2D.py') in result.stdout
