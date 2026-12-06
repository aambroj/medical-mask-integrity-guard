import numpy as np
import pytest
from scipy.ndimage import rotate

from mask_integrity import audit_masks


def codes(report):
    return {entry["code"] for entry in report["issues"]}


def synthetic_mask():
    x = np.zeros((32, 32, 32), dtype=np.uint8)
    x[9:23, 9:23, 9:23] = 1
    x[4:6, 4:6, 4:6] = 2  # A deliberately tiny structure
    return x


def test_exact_unchanged_labels_pass():
    x = synthetic_mask()
    r = audit_masks(x, x.copy())
    assert r["status"] == "pass"
    assert r["allowed_labels"] == [0, 1, 2]


def test_nearest_rotation_preserves_classes():
    x = synthetic_mask()
    y = rotate(x, 19.0, axes=(0, 1), reshape=False, order=0, mode="constant", cval=0)
    r = audit_masks(x, y)
    assert "FRACTIONAL_LABELS" not in codes(r)
    assert "UNEXPECTED_LABEL_VALUES" not in codes(r)


def test_linear_rotation_creates_soft_labels():
    x = synthetic_mask().astype(float)
    y = rotate(x, 19.0, axes=(0, 1), reshape=False, order=1, mode="constant", cval=0)
    r = audit_masks(x, y)
    assert r["status"] == "fail"
    assert "FRACTIONAL_LABELS" in codes(r)
    assert "UNEXPECTED_LABEL_VALUES" in codes(r)
    assert next(z["count"] for z in r["issues"] if z["code"] == "FRACTIONAL_LABELS") > 0


def test_unexpected_integer_class_is_error():
    x = synthetic_mask()
    y = x.copy()
    y[0, 0, 0] = 7
    r = audit_masks(x, y)
    assert r["status"] == "fail"
    assert "UNEXPECTED_LABEL_VALUES" in codes(r)
    assert "FRACTIONAL_LABELS" not in codes(r)


def test_missing_small_structure_warns_by_default():
    x = synthetic_mask()
    y = x.copy()
    y[y == 2] = 0
    r = audit_masks(x, y)
    assert r["status"] == "warning"
    assert "CLASS_DISAPPEARED" in codes(r)


def test_missing_required_structure_fails():
    x = synthetic_mask()
    y = x.copy()
    y[y == 2] = 0
    r = audit_masks(x, y, required_labels=[2])
    assert r["status"] == "fail"
    assert "CLASS_DISAPPEARED" in codes(r)


def test_nonfinite_values_rejected():
    x = synthetic_mask()
    y = x.astype(float)
    y[0, 0, 0] = np.nan
    r = audit_masks(x, y)
    assert r["status"] == "fail"
    assert "NONFINITE_VALUES" in codes(r)


def test_shape_change_warns_without_unsupported_overlap_claim():
    x = synthetic_mask()
    y = x[:16].copy()
    r = audit_masks(x, y)
    assert "SHAPE_CHANGED" in codes(r)
    assert r["status"] == "warning"
    r2 = audit_masks(x, y, require_same_shape=True)
    assert r2["status"] == "fail"


def test_probability_map_is_not_silently_accepted_as_discrete_reference():
    x = np.full((8, 8), 0.4)
    with pytest.raises(ValueError, match="fractional"):
        audit_masks(x, x)


def test_does_not_mutate_input():
    x = synthetic_mask()
    y = x.astype(float)
    y[5, 5, 5] = 0.25
    old_x, old_y = x.copy(), y.copy()
    audit_masks(x, y)
    assert np.array_equal(x, old_x)
    assert np.array_equal(y, old_y)


def test_expected_vocabulary_rejects_malformed_reference():
    x = synthetic_mask()
    with pytest.raises(ValueError, match="outside allowed_labels"):
        audit_masks(x, x, allowed_labels=[0, 1])


def test_negative_sentinel_labels_allowed():
    x = np.array([[-1, 0], [1, 1]], dtype=np.int16)
    assert audit_masks(x, x)["status"] == "pass"


@pytest.mark.parametrize('angle', [3.0, 7.0, 11.0, 17.0, 23.0, 31.0, 43.0])
def test_multiple_3d_rotations_detect_interpolation(angle):
    x = np.zeros((28, 28, 28), dtype=np.uint8)
    x[7:22, 8:19, 9:21] = 1
    y_near = rotate(x, angle, axes=(1, 2), order=0, reshape=False)
    y_linear = rotate(x.astype(float), angle, axes=(1, 2), order=1, reshape=False)
    near = audit_masks(x, y_near)
    linear = audit_masks(x, y_linear)
    assert near['status'] == 'pass'
    assert linear['status'] == 'fail'
    assert 'FRACTIONAL_LABELS' in codes(linear)


def test_large_unsigned_integer_labels_are_not_silently_truncated():
    huge = 2**63 + 13
    x = np.array([[0, huge], [huge, 0]], dtype=np.uint64)
    y = x.copy()
    assert audit_masks(x, y)['status'] == 'pass'
    y[0, 1] = huge + 1
    assert 'UNEXPECTED_LABEL_VALUES' in codes(audit_masks(x, y))


def test_spatially_wrong_but_valid_labels_not_detected_without_geometric_reference():
    x = np.zeros((16, 16), dtype=np.uint8)
    x[3:9, 3:9] = 1
    shifted = np.roll(x, 2, axis=0)
    # Known limitation: value-vocabulary validation cannot detect wrong anatomy.
    assert audit_masks(x, shifted)['status'] == 'pass'


def test_pytorch_3d_grid_sample_categorical_invariant():
    """Independent PyTorch resampling, closer to MONAI's grid-sample backend."""
    torch = pytest.importorskip('torch')
    import torch.nn.functional as F

    image = torch.zeros((1, 1, 32, 32, 32), dtype=torch.float32)
    image[:, :, 8:24, 8:24, 8:24] = 1.0
    angle = 0.35
    import math
    theta = torch.tensor([[
        [math.cos(angle), -math.sin(angle), 0.0, 0.0],
        [math.sin(angle), math.cos(angle), 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]], dtype=torch.float32)
    grid = F.affine_grid(theta, image.shape, align_corners=False)
    nearest = F.grid_sample(image, grid, mode='nearest', align_corners=False)
    linear = F.grid_sample(image, grid, mode='bilinear', align_corners=False)

    x = image[0, 0].numpy()
    r_near = audit_masks(x, nearest[0, 0].numpy())
    r_linear = audit_masks(x, linear[0, 0].numpy())
    assert r_near['status'] == 'pass'
    assert r_linear['status'] == 'fail'
    assert 'FRACTIONAL_LABELS' in codes(r_linear)
