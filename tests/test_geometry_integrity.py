import numpy as np
import pytest
from geometry_integrity import audit_grid_alignment


def test_exact_matching_3d_grids_pass():
    a = np.eye(4)
    a[:3, :3] *= 0.8
    assert audit_grid_alignment((25, 30, 40), (25, 30, 40), a, a)["status"] == "pass"


def test_same_shape_but_shifted_header_fails():
    a = np.eye(4)
    b = a.copy()
    b[0, 3] = 3.0
    r = audit_grid_alignment((25, 30, 40), (25, 30, 40), a, b)
    assert r["status"] == "fail"
    assert r["max_corner_separation_mm"] == pytest.approx(3.0)


def test_opposite_axis_orientation_fails_with_same_shape():
    a = np.eye(4)
    b = a.copy()
    b[0, 0] = -1
    b[0, 3] = 15
    r = audit_grid_alignment((16, 20, 20), (16, 20, 20), a, b)
    assert r["status"] == "fail"
    assert r["max_corner_separation_mm"] == pytest.approx(15.0)


def test_spacing_diff_detected():
    a = np.eye(4)
    b = a.copy()
    b[1, 1] = 1.2
    r = audit_grid_alignment((16, 20, 20), (16, 20, 20), a, b)
    assert r["status"] == "fail"
    assert r["max_corner_separation_mm"] == pytest.approx(3.8)


def test_same_world_grid_but_shapes_differ_is_error():
    a = np.eye(4)
    r = audit_grid_alignment((18, 19, 20), (16, 19, 20), a, a)
    assert r["status"] == "fail"
    assert r["max_corner_separation_mm"] == 0.0


def test_small_affine_rounding_respects_declared_tolerance():
    a = np.eye(4)
    b = a.copy()
    b[0, 3] = 0.003
    assert audit_grid_alignment((10, 10), (10, 10), a, b, tolerance_mm=0.01)["status"] == "pass"
    assert audit_grid_alignment((10, 10), (10, 10), a, b, tolerance_mm=0.001)["status"] == "fail"


def test_2d_affine_check():
    a = np.eye(4)
    b = a.copy()
    b[1, 3] = 0.5
    assert audit_grid_alignment((7, 9), (7, 9), a, b)["status"] == "fail"


@pytest.mark.parametrize("bad", [
    np.zeros((4, 4)),
    np.eye(3),
    np.diag([1, 1, 1, 2]),
    np.full((4, 4), np.nan),
])
def test_invalid_affines_fail_closed(bad):
    with pytest.raises(ValueError):
        audit_grid_alignment((8, 8, 8), (8, 8, 8), np.eye(4), bad)


def test_invalid_tolerance_rejected():
    with pytest.raises(ValueError, match="tolerance_mm"):
        audit_grid_alignment((8, 8), (8, 8), np.eye(4), np.eye(4), tolerance_mm=float('nan'))


def test_array_contents_can_be_wrong_but_metadata_check_passes_documented_limit():
    """Exact header equivalence is not a guarantee of matching anatomy."""
    assert audit_grid_alignment((15, 15, 15), (15, 15, 15), np.eye(4), np.eye(4))["status"] == "pass"


@pytest.mark.parametrize('offset', [0.02, 0.1, 0.5, 1.0, 3.0])
def test_shifted_mask_detected_at_multiple_physical_offsets(offset):
    a = np.eye(4)
    b = a.copy()
    b[2, 3] = offset
    report = audit_grid_alignment((16, 16, 16), (16, 16, 16), a, b)
    assert report['status'] == 'fail'
    assert report['max_corner_separation_mm'] == pytest.approx(offset)


def test_invalid_shapes_rejected():
    for shape in ((0, 2), (-1, 2, 3), (2,), (1, 1, 1, 1)):
        with pytest.raises(ValueError, match='shape'):
            audit_grid_alignment(shape, shape, np.eye(4), np.eye(4))


def test_mixed_spatial_dimensions_rejected():
    with pytest.raises(ValueError, match='spatial dimensions'):
        audit_grid_alignment((8, 8), (8, 8, 8), np.eye(4), np.eye(4))
