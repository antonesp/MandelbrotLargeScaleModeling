"""Fail a batch element if its structured result does not match the workload."""
import argparse
import json
from pathlib import Path
from benchmark_reporting import CSV_FIELDS, SCHEMA_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--implementation', required=True)
    parser.add_argument('--cores', type=int, required=True)
    parser.add_argument('--n-int', type=int, required=True)
    parser.add_argument('--iterations', type=int, required=True)
    args = parser.parse_args()
    record = json.loads(args.path.read_text())
    if set(record) != set(CSV_FIELDS):
        parser.error('Result schema does not match the common CSV schema')
    expected = {'schema_version': SCHEMA_VERSION, 'implementation': args.implementation,
                'cores': args.cores, 'n_int': args.n_int, 'iterations': args.iterations,
                'requested_iterations': args.iterations, 'tolerance': -1.0}
    for key, value in expected.items():
        if record.get(key) != value:
            parser.error(f'Result mismatch for {key}: {record.get(key)!r} != {value!r}')
    if record['kernel'] == 'numba' and record['numba_threads'] != 1:
        parser.error('Numba batch benchmark must use one thread per MPI rank')


if __name__ == '__main__':
    main()
