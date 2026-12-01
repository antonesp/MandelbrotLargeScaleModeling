"""Single source of truth for workloads, job-array profiles and CSV identity.

Strong schedule: original par1D.sh / _2nodes / _3nodes, plus seq.sh at P=1.
Weak schedule: original grid sizes, with a fixed 20 iterations at EVERY size.
Strong and weak are separate experiments; compare matched experiment/rank rows.
No solver or placement has its own iteration table.
"""
from __future__ import annotations
import argparse
import json
from dataclasses import asdict, dataclass

STRONG_N_INT = 1000
STRONG_ITERATIONS = {
    1: 25, 4: 72, 8: 108, 12: 108, 16: 156, 20: 192, 24: 222,
    28: 270, 32: 300, 36: 330, 40: 342, 44: 366, 48: 408,
    52: 426, 56: 450, 60: 492, 64: 498, 68: 534, 72: 594,
}
WEAK_N_INT = {
    1: 500, 2: 630, 4: 794, 8: 1000, 16: 1260, 24: 1442,
    32: 1587, 40: 1710, 48: 1817, 56: 1913, 64: 2000, 72: 2080,
}
WEAK_ITERATIONS = 20
TOLERANCE = -1.0
IMPLEMENTATIONS = ('par1D', 'sheet', 'par2D', 'par2D_numba', 'square')
ENTRY_POINTS = {
    'par1D': 'par1D.py', 'sheet': 'poisson_solver_par_sheet.py',
    'par2D': 'par2D.py', 'par2D_numba': 'par2D_numba.py',
    'square': 'par_imp_square.py', 'template': 'Timing_Template.py',
}
PROFILES = {
    'strong_base': (1,),
    'strong_small': (4, 8, 12, 16, 20, 24),
    'strong_medium': (28, 32, 36, 40, 44, 48),
    'strong_large': (52, 56, 60, 64, 68, 72),
    'strong_small_medium': (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48),
    'weak_small': (1, 2, 4, 8, 16, 24),
    'weak_large': (32, 40, 48, 56, 64, 72),
}


@dataclass(frozen=True)
class Experiment:
    experiment: str
    cores: int
    n_int: int
    max_it: int
    tolerance: float = TOLERANCE


def resolve(profile: str, index: int, n_int: int | None = None,
            iterations: int | None = None) -> Experiment:
    if profile not in PROFILES:
        raise ValueError(f'Unknown profile: {profile}')
    ranks = PROFILES[profile]
    if not 1 <= index <= len(ranks):
        raise ValueError(f'Array index {index} outside 1..{len(ranks)} for {profile}')
    cores = ranks[index - 1]
    experiment = 'weak' if profile.startswith('weak_') else 'strong'
    default_n = WEAK_N_INT[cores] if experiment == 'weak' else STRONG_N_INT
    default_it = WEAK_ITERATIONS if experiment == 'weak' else STRONG_ITERATIONS[cores]
    n, it = default_n if n_int is None else n_int, default_it if iterations is None else iterations
    if n < 1 or it < 1:
        raise ValueError('Grid size and iteration count must be positive')
    return Experiment(experiment, cores, n, it)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=PROFILES, required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--n-int', type=int)
    parser.add_argument('--iterations', type=int)
    parser.add_argument('--format', choices=('json', 'tsv'), default='json')
    args = parser.parse_args(argv)
    try:
        config = resolve(args.profile, args.index, args.n_int, args.iterations)
    except ValueError as exc:
        parser.error(str(exc))
    if args.format == 'tsv':
        print(config.experiment, config.cores, config.n_int, config.max_it, config.tolerance, sep='\t')
    else:
        print(json.dumps(asdict(config), sort_keys=True))


if __name__ == '__main__':
    main()
