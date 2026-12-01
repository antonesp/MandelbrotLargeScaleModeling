"""One Timing_Template-style summary and one machine-readable schema.

All rates use global work and a global MAX duration. Memory bandwidth is the
same 240-byte/LUP comparison model as the original template, not measured DRAM
traffic. CSV is written directly, never parsed from rounded display text.
"""
from __future__ import annotations
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1
TIME_NAMES = ('total_time', 'overhead_time', 'loop_time', 'compute_time',
              'comm_time', 'validation_time')
BYTES_PER_UPDATE = 240.0
FLOPS_PER_UPDATE = 9.0
CSV_FIELDS = (
    'schema_version', 'implementation', 'decomposition', 'kernel',
    'experiment', 'profile', 'placement', 'cores', 'n_int', 'dx',
    'requested_iterations', 'tolerance', 'iterations', 'proc_x', 'proc_y', 'proc_z',
    'internal_interface_area', 'comm_points_per_iter', 'comm_bytes_per_iter',
    *[f'{name}_{bound}' for name in TIME_NAMES for bound in ('max', 'min')],
    'steady_error', 'true_error', 'total_updates', 'iter_per_s',
    'e2e_mlup', 'e2e_memband_mbs', 'e2e_mflops',
    'comp_mlup', 'comp_memband_mbs', 'comp_mflops',
    'single_grid_kb', 'total_mem_kb', 'allocated_solver_mem_kb',
    'local_solver_mem_kb_max', 'local_solver_mem_kb_min',
    'bytes_per_update_model', 'flops_per_update_model', 'numba_threads',
    'python_version', 'numpy_version', 'mpi4py_version', 'numba_version',
    'mpi_library_version', 'hosts', 'mpi_map_by', 'mpi_bind_to',
    'job_id', 'job_index', 'repeat', 'run_id', 'allocated_slots', 'max_mem_mb',
)


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def build_record(metadata: Mapping[str, Any], max_times: Sequence[float],
                 min_times: Sequence[float], iterations: int,
                 steady_error: float, true_error: float) -> dict[str, Any]:
    if len(max_times) != len(TIME_NAMES) or len(min_times) != len(TIME_NAMES):
        raise ValueError('Incorrect timing vector length')
    record = dict.fromkeys(CSV_FIELDS)
    record.update(metadata)
    record['schema_version'] = SCHEMA_VERSION
    record['iterations'] = int(iterations)
    record['steady_error'] = float(steady_error)
    record['true_error'] = float(true_error)
    for i, name in enumerate(TIME_NAMES):
        lo, hi = float(min_times[i]), float(max_times[i])
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi):
            raise ValueError(f'Invalid global timing range for {name}: {lo}, {hi}')
        record[f'{name}_max'] = hi
        record[f'{name}_min'] = lo
    if not math.isfinite(steady_error) or not math.isfinite(true_error):
        raise ValueError('Solver produced a non-finite error')
    n = int(record['n_int'])
    total_updates = n**3 * iterations
    record['total_updates'] = total_updates
    record['dx'] = 2.0 / (n + 1)
    record['iter_per_s'] = ratio(iterations, record['loop_time_max'])
    for prefix, denominator in (('e2e', record['loop_time_max']),
                                ('comp', record['compute_time_max'])):
        mlup = ratio(total_updates, denominator * 1e6)
        record[f'{prefix}_mlup'] = mlup
        record[f'{prefix}_memband_mbs'] = mlup * BYTES_PER_UPDATE
        record[f'{prefix}_mflops'] = mlup * FLOPS_PER_UPDATE
    record['single_grid_kb'] = (n + 2)**3 * 8 / 1e3
    record['total_mem_kb'] = record['single_grid_kb'] * 4
    record['bytes_per_update_model'] = BYTES_PER_UPDATE
    record['flops_per_update_model'] = FLOPS_PER_UPDATE
    record['comm_bytes_per_iter'] = int(record['comm_points_per_iter']) * 8
    return record


def format_summary(r: Mapping[str, Any]) -> str:
    """Keep the template's sections, columns and performance definitions."""
    total, loop = r['total_time_max'], r['loop_time_max']
    lines = [
        f"\n{' Simulation Summary ':=^76}",
        f"Problem & Decomposition ({r['cores']} ranks: {r['proc_x']}x{r['proc_y']}x{r['proc_z']})",
        f"  {'Implementation:':<28} {r['implementation']} ({r['kernel']})",
        f"  {'Interior grid:':<28} {r['n_int']}^3 ({r['n_int']**3:,} points)",
        f"  {'Internal interface area:':<28} {r['internal_interface_area']:>10,d} points",
        f"  {'Communication volume/iter:':<28} {r['comm_points_per_iter']:>10,d} doubles "
        f"({r['comm_bytes_per_iter']/1e3:,.1f} KB)",
        '', f"Timing (Global Max / Min across {r['cores']} ranks)",
        f"  {'Phase':<28} {'Max Time':>12} {'Min Time':>12} {'Share':>18}",
        f"  {'-' * 72}",
    ]
    phases = (
        ('Total wall time:', 'total_time', '100.00%'),
        ('Setup / overhead time:', 'overhead_time', f"{100*ratio(r['overhead_time_max'],total):6.2f}% of total"),
        ('Solver loop wall time:', 'loop_time', f"{100*ratio(loop,total):6.2f}% of total"),
        ('  \u251c\u2500 Compute (stencil+diff):', 'compute_time', f"{100*ratio(r['compute_time_max'],loop):6.2f}% of loop"),
        ('  \u2514\u2500 Communication (MPI):', 'comm_time', f"{100*ratio(r['comm_time_max'],loop):6.2f}% of loop"),
        ('Final validation time:', 'validation_time', f"{100*ratio(r['validation_time_max'],total):6.2f}% of total"),
    )
    for label, key, share in phases:
        lines.append(f"  {label:<28} {r[key+'_max']:>10.5f} s {r[key+'_min']:>10.5f} s {share:>18}")
    lines.extend([
        f"  {'Iteration rate (at max):':<28} {r['iter_per_s']:>10,.2f} it/s",
        '', f"Convergence (it = {r['iterations']:,})",
        f"  {'Steady-state error:':<28} {r['steady_error']:>10.3e}",
        f"  {'True final error:':<28} {r['true_error']:>10.3e}",
        '', f"Performance (1 Grid: {r['single_grid_kb']:,.1f} KB | Total 4 Arrays: {r['total_mem_kb']:,.1f} KB)",
        f"  {'Metric':<28} {'End-to-End (w/ MPI)':>20} {'Compute-Only':>20}",
        f"  {'-' * 72}",
        f"  {'Throughput (MLUP/s):':<28} {r['e2e_mlup']:>20.2f} {r['comp_mlup']:>20.2f}",
        f"  {'Memory bandwidth (MB/s):':<28} {r['e2e_memband_mbs']:>20.2f} {r['comp_memband_mbs']:>20.2f}",
        f"  {'Compute rate (MFLOP/s):':<28} {r['e2e_mflops']:>20.2f} {r['comp_mflops']:>20.2f}",
        f"  {'Allocated 4 arrays:':<28} {r['allocated_solver_mem_kb']:,.1f} KB across ranks (including local halos)",
        '  Bandwidth is modelled at 240 bytes/LUP; FLOPs at 9/LUP.',
        '  The 4-array figures exclude temporaries, MPI buffers and Python/JIT runtime.',
        '  Phase maxima may come from different ranks; their shares need not sum to 100%.',
        '=' * 76, '',
    ])
    return '\n'.join(lines)


def version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return 'not-installed'


def lsf_peak_memory_mb() -> float | None:
    """Query job peak-so-far AFTER timing; absent/failed LSF data stays null."""
    job_id = os.environ.get('LSB_JOBID')
    if not job_id or not shutil.which('bjobs'):
        return None
    job_index = os.environ.get('LSB_JOBINDEX')
    spec = f'{job_id}[{job_index}]' if job_index and job_index != '0' else job_id
    env = dict(os.environ, LSB_UNIT_FOR_JOBS_DISPLAY='M')
    try:
        completed = subprocess.run(['bjobs', '-noheader', '-o', 'max_mem', spec],
                                   env=env, capture_output=True, text=True,
                                   timeout=10, check=True)
        match = re.search(r'\d+(?:\.\d+)?', completed.stdout)
        return float(match.group()) if match else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def enrich_record(record: dict[str, Any]) -> dict[str, Any]:
    """Record provenance outside all measured intervals."""
    record.update(python_version=platform.python_version(), numpy_version=version('numpy'),
                  mpi4py_version=version('mpi4py'), numba_version=version('numba'),
                  max_mem_mb=lsf_peak_memory_mb())
    for field, env_name, default in (
        ('profile', 'BENCH_PROFILE', 'manual'),
        ('placement', 'BENCH_PLACEMENT', 'manual'),
        ('mpi_map_by', 'BENCH_MPI_MAP_BY', ''),
        ('mpi_bind_to', 'BENCH_MPI_BIND_TO', ''),
        ('job_id', 'LSB_JOBID', ''), ('job_index', 'LSB_JOBINDEX', ''),
        ('repeat', 'BENCH_REPEAT', '1'), ('run_id', 'BENCH_RUN_ID', ''),
        ('allocated_slots', 'LSB_DJOB_NUMPROC', ''),
    ):
        record[field] = os.environ.get(env_name, default)
    return record


def _atomic_write(path: str | Path, writer) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{target.name}.', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            writer(stream)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_outputs(record: Mapping[str, Any], csv_path=None, json_path=None) -> None:
    unknown = set(record) - set(CSV_FIELDS)
    if unknown:
        raise ValueError(f'Unknown output fields: {sorted(unknown)}')
    if csv_path:
        def write_csv(stream):
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerow(record)
        _atomic_write(csv_path, write_csv)
    if json_path:
        _atomic_write(json_path, lambda stream: json.dump(record, stream, indent=2, allow_nan=False))
