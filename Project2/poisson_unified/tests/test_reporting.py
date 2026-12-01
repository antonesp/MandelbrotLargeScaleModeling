import csv
import json
import math
import numpy as np
import pytest
from benchmark_reporting import build_record, CSV_FIELDS, format_summary, write_outputs, lsf_peak_memory_mb


def record():
    return build_record({'n_int':10,'cores':4,'implementation':'par2D','kernel':'numpy',
                         'proc_x':2,'proc_y':2,'proc_z':1,'internal_interface_area':200,
                         'comm_points_per_iter':400,'allocated_solver_mem_kb':100.,
                         'requested_iterations':10,'tolerance':-1.0},
                        [12.,2.,8.,5.,2.,2.], [10.,1.,7.,4.,1.,1.], 10, 0.1, 0.2)


def test_rates_share_correct_denominators():
    r=record()
    assert r['total_updates'] == 10000
    assert r['e2e_mlup'] == 10000/(8*1e6)
    assert r['comp_mlup'] == 10000/(5*1e6)
    assert r['iter_per_s'] == 10/8
    for prefix in ['e2e','comp']:
        assert r[prefix+'_memband_mbs'] == r[prefix+'_mlup']*240
        assert r[prefix+'_mflops'] == r[prefix+'_mlup']*9
    assert r['single_grid_kb'] == 12**3*8/1e3
    assert r['total_mem_kb'] == r['single_grid_kb']*4
    assert r['comm_bytes_per_iter'] == 3200


def test_unrounded_csv_json_and_template_labels(tmp_path):
    r=record()
    r['true_error'] = 1.2345678901234567e-12
    r['hosts'] = 'hostA,hostB'
    r['mpi_library_version'] = 'MPI test, version 1\nsecond line'
    write_outputs(r,tmp_path/'results.csv',tmp_path/'results.json')
    with (tmp_path/'results.csv').open(newline='') as stream:
        reader=csv.DictReader(stream)
        rows=list(reader)
        assert tuple(reader.fieldnames) == CSV_FIELDS
    assert len(rows)==1
    assert float(rows[0]['true_error']) == r['true_error']
    assert rows[0]['hosts'] == 'hostA,hostB'
    assert json.loads((tmp_path/'results.json').read_text()) == r
    text=format_summary(r)
    for label in ['Simulation Summary','Problem & Decomposition','Global Max / Min',
                  'Solver loop wall time:', 'Compute (stencil+diff):',
                  'Communication (MPI):','End-to-End (w/ MPI)','Compute-Only',
                  'True final error:', '240 bytes/LUP']:
        assert label in text


def test_missing_lsf_is_null(monkeypatch):
    monkeypatch.delenv('LSB_JOBID',raising=False)
    assert lsf_peak_memory_mb() is None


def test_invalid_timings_rejected():
    with pytest.raises(ValueError):
        build_record({}, [1.]*6, [2.]*6, 1, .1, .1)
