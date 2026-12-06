import json
from pathlib import Path

import numpy as np
import pytest

from mask_integrity import main as original_main
from medical_qa_gate import main as gate_main


def files(tmp_path):
    a = np.zeros((8, 8, 8), dtype=np.uint8)
    a[2:6, 2:6, 2:6] = 1
    p, q = tmp_path / 'before.npy', tmp_path / 'after.npy'
    np.save(p, a)
    np.save(q, a)
    return p, q


def test_original_main_pass(tmp_path, capsys):
    p, q = files(tmp_path)
    assert original_main([str(p), str(q), '--allowed-labels', '0,1']) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'pass'


def test_original_main_fail_on_fractional(tmp_path, capsys):
    p, q = files(tmp_path)
    y = np.load(q).astype(float)
    y[3, 3, 3] = 0.3
    np.save(q, y)
    assert original_main([str(p), str(q)]) == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'fail'


def test_original_main_malformed_suffix_raises(tmp_path):
    p, q = files(tmp_path)
    with pytest.raises(SystemExit):
        original_main([str(p), str(q.with_suffix('.txt'))])


def test_gate_main_nominal_and_affine(tmp_path, capsys):
    p, q = files(tmp_path)
    a = tmp_path / 'a.json'
    b = tmp_path / 'b.json'
    a.write_text(json.dumps(np.eye(4).tolist()))
    b.write_text(json.dumps(np.eye(4).tolist()))
    args = [str(p), str(q), '--allowed-labels', '0,1',
            '--image-spatial-shape', '8,8,8', '--image-affine', str(a), '--mask-affine', str(b)]
    assert gate_main(args) == 0
    assert json.loads(capsys.readouterr().out)['overall_status'] == 'pass'


def test_gate_main_rejects_bad_metadata(tmp_path):
    p, q = files(tmp_path)
    a = tmp_path / 'a.txt'
    a.write_text('[]')
    with pytest.raises(SystemExit):
        gate_main([str(p), str(q), '--image-spatial-shape', '8,8,8',
                   '--image-affine', str(a), '--mask-affine', str(a)])


def test_gate_main_rejects_missing_grid_assertion(tmp_path):
    p, q = files(tmp_path)
    with pytest.raises(SystemExit):
        gate_main([str(p), str(q), '--component-labels', '1'])


def test_gate_main_components_and_warning_policy(tmp_path, capsys):
    p, q = files(tmp_path)
    y = np.load(q)
    y[:] = 0
    np.save(q, y)
    args = [str(p), str(q), '--component-labels', '1', '--confirm-unchanged-voxel-grid']
    assert gate_main(args) == 0
    assert json.loads(capsys.readouterr().out)['overall_status'] == 'warning'
    assert gate_main(args + ['--fail-on-warning']) == 2


def test_original_main_empty_reference_rejected(tmp_path):
    p, q = files(tmp_path)
    np.save(p, np.empty((0, 0), dtype=np.uint8))
    with pytest.raises(SystemExit):
        original_main([str(p), str(q)])
