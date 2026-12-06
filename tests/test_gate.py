import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from medical_qa_gate import run_checks


def mask():
    x = np.zeros((16, 16, 16), dtype=np.uint8)
    x[2:4, 2:4, 2:4] = 1
    x[7:13, 7:13, 7:13] = 1
    return x


def test_aggregates_good_array_and_geometry():
    x = mask()
    r = run_checks(x, x, image_spatial_shape=x.shape,
                   image_affine=np.eye(4), mask_affine=np.eye(4),
                   component_labels=[1], unchanged_voxel_grid_confirmed=True)
    assert r['overall_status'] == 'pass'
    assert len(r['reports']) == 3


def test_components_flag_partial_disappearance_when_value_guard_passes():
    x = mask()
    y = x.copy()
    y[2:4, 2:4, 2:4] = 0
    r = run_checks(x, y, component_labels=[1], unchanged_voxel_grid_confirmed=True)
    assert r['overall_status'] == 'warning'
    assert r['reports']['categorical_values']['status'] == 'pass'
    assert r['reports']['component_retention']['status'] == 'warning'


def test_geometry_fails_when_affine_differs():
    x = mask()
    b = np.eye(4)
    b[1, 3] = 2.0
    r = run_checks(x, x, image_spatial_shape=x.shape, image_affine=np.eye(4), mask_affine=b)
    assert r['overall_status'] == 'fail'
    assert r['reports']['image_mask_grid']['max_corner_separation_mm'] == pytest.approx(2)


def test_invalid_categorical_mask_skips_components():
    x = mask()
    y = x.astype(float)
    y[4, 4, 4] = 0.3
    r = run_checks(x, y, component_labels=[1], unchanged_voxel_grid_confirmed=True)
    assert r['overall_status'] == 'fail'
    assert r['reports']['component_retention']['status'] == 'not_run'


def test_command_line_reports_and_warning_policy(tmp_path):
    x = mask()
    y = x.copy()
    y[2:4, 2:4, 2:4] = 0
    before, after = tmp_path / 'before.npy', tmp_path / 'after.npy'
    np.save(before, x)
    np.save(after, y)
    cli = Path(__file__).resolve().parents[1] / 'medical_qa_gate.py'
    base = [sys.executable, str(cli), str(before), str(after),
            '--component-labels', '1', '--confirm-unchanged-voxel-grid']
    allowed = subprocess.run(base, capture_output=True, text=True, check=False)
    assert allowed.returncode == 0
    assert json.loads(allowed.stdout)['overall_status'] == 'warning'
    strict = subprocess.run(base + ['--fail-on-warning'], capture_output=True, text=True, check=False)
    assert strict.returncode == 2


def test_cli_rejects_component_checks_without_explicit_grid_assertion(tmp_path):
    x = mask()
    before, after = tmp_path / 'before.npy', tmp_path / 'after.npy'
    np.save(before, x)
    np.save(after, x)
    cli = Path(__file__).resolve().parents[1] / 'medical_qa_gate.py'
    p = subprocess.run([sys.executable, str(cli), str(before), str(after), '--component-labels', '1'],
                       capture_output=True, text=True, check=False)
    assert p.returncode != 0
    assert 'requires --confirm-unchanged-voxel-grid' in p.stderr


def test_large_number_of_components_is_handled():
    x = np.zeros((72, 72), dtype=np.uint8)
    x[::3, ::3] = 1
    from component_integrity import audit_component_retention
    r = audit_component_retention(x, x, labels=[1], same_voxel_grid_verified=True)
    assert r['status'] == 'pass'
    assert r['components_checked_by_label']['1'] == 24*24


def test_cli_accepts_affine_json_and_reports_mismatch(tmp_path):
    x = mask()
    before, after = tmp_path / 'before.npy', tmp_path / 'after.npy'
    np.save(before, x)
    np.save(after, x)
    img_aff = tmp_path / 'image-affine.json'
    mask_aff = tmp_path / 'mask-affine.json'
    a = np.eye(4)
    b = a.copy()
    b[0, 3] = 2.5
    img_aff.write_text(json.dumps(a.tolist()), encoding='utf-8')
    mask_aff.write_text(json.dumps(b.tolist()), encoding='utf-8')
    cli = Path(__file__).resolve().parents[1] / 'medical_qa_gate.py'
    cmd = [sys.executable, str(cli), str(before), str(after),
           '--image-spatial-shape', '16,16,16',
           '--image-affine', str(img_aff), '--mask-affine', str(mask_aff)]
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert p.returncode == 2
    report = json.loads(p.stdout)
    assert report['reports']['image_mask_grid']['max_corner_separation_mm'] == pytest.approx(2.5)


def test_cli_no_pickle_payload_loading(tmp_path):
    before, after = tmp_path / 'before.npy', tmp_path / 'after.npy'
    np.save(before, np.array([['unsafe']], dtype=object), allow_pickle=True)
    np.save(after, mask())
    cli = Path(__file__).resolve().parents[1] / 'medical_qa_gate.py'
    p = subprocess.run([sys.executable, str(cli), str(before), str(after)],
                       capture_output=True, text=True, check=False)
    assert p.returncode != 0
    assert 'Python objects in dtype' in p.stderr or 'Object arrays cannot be loaded' in p.stderr


def test_combined_gate_rejects_incomplete_grid_metadata():
    with pytest.raises(ValueError, match='must all be supplied'):
        run_checks(mask(), mask(), image_affine=np.eye(4))


def test_pass_report_explicitly_lists_unperformed_checks():
    x = mask()
    r = run_checks(x, x)
    assert r['overall_status'] == 'pass'
    assert r['verification_scope'] == ['categorical_values']
    assert set(r['checks_not_performed']) == {'image_mask_grid', 'component_retention'}
    assert r['not_a_medical_device'] is True
