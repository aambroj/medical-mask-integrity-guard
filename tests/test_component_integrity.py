import numpy as np
import pytest
from component_integrity import audit_component_retention


def two_islands():
    x = np.zeros((24, 24, 24), dtype=np.uint8)
    x[2:6, 2:6, 2:6] = 1
    x[12:22, 12:22, 12:22] = 1
    return x


def test_passes_unchanged_two_islands():
    x = two_islands()
    r = audit_component_retention(x, x.copy(), labels=[1], same_voxel_grid_verified=True)
    assert r['status'] == 'pass'
    assert r['components_checked_by_label']['1'] == 2


def test_detects_loss_of_island_when_label_still_exists():
    x = two_islands()
    y = x.copy()
    y[2:6, 2:6, 2:6] = 0
    r = audit_component_retention(x, y, labels=[1], same_voxel_grid_verified=True)
    assert r['status'] == 'warning'
    assert len(r['issues']) == 1
    assert r['issues'][0]['original_voxels'] == 64
    assert r['issues'][0]['retained_fraction'] == 0.0


def test_existing_value_guard_misses_partial_component_loss():
    from mask_integrity import audit_masks
    x = two_islands()
    y = x.copy()
    y[2:6, 2:6, 2:6] = 0
    assert audit_masks(x, y)['status'] == 'pass'
    assert audit_component_retention(x, y, labels=[1], same_voxel_grid_verified=True)['status'] == 'warning'


def test_threshold_affects_warning():
    x = two_islands()
    y = x.copy()
    y[2:5, 2:6, 2:6] = 0  # one quarter retained
    a = audit_component_retention(x, y, labels=[1], same_voxel_grid_verified=True,
                                  min_retained_fraction=0.20)
    b = audit_component_retention(x, y, labels=[1], same_voxel_grid_verified=True,
                                  min_retained_fraction=0.30)
    assert a['status'] == 'pass'
    assert b['status'] == 'warning'


def test_rejects_unverified_grid():
    x = two_islands()
    with pytest.raises(ValueError, match='same_voxel_grid_verified'):
        audit_component_retention(x, x, labels=[1])


def test_rejects_shape_differences():
    x = two_islands()
    with pytest.raises(ValueError, match='same grid'):
        audit_component_retention(x, x[:20], labels=[1], same_voxel_grid_verified=True)


def test_accepts_integer_valued_float_labels_used_by_monai():
    x = two_islands()
    r = audit_component_retention(x.astype(np.float32), x.astype(np.float32),
                                  labels=[1], same_voxel_grid_verified=True)
    assert r['status'] == 'pass'


def test_rejects_fractional_float_probabilities():
    x = two_islands().astype(np.float32)
    x[0, 0, 0] = 0.75
    with pytest.raises(ValueError, match='integer-valued'):
        audit_component_retention(x, x, labels=[1], same_voxel_grid_verified=True)


def test_can_skip_tiny_unreliable_components():
    x = two_islands()
    y = x.copy()
    y[2:6, 2:6, 2:6] = 0
    r = audit_component_retention(x, y, labels=[1], same_voxel_grid_verified=True, min_component_voxels=65)
    assert r['status'] == 'pass'
    assert r['components_checked_by_label']['1'] == 1


def test_does_not_modify_arrays():
    x = two_islands()
    y = x.copy()
    old_x, old_y = x.copy(), y.copy()
    audit_component_retention(x, y, labels=[1], same_voxel_grid_verified=True)
    assert np.array_equal(x, old_x) and np.array_equal(y, old_y)


def test_valid_two_dimensional_case():
    x = np.zeros((12, 12), dtype=np.int16)
    x[1:3, 1:3] = 3
    x[7:9, 7:9] = 3
    y = x.copy()
    y[1:3, 1:3] = 0
    r = audit_component_retention(x, y, labels=[3], same_voxel_grid_verified=True)
    assert len(r['issues']) == 1


def test_overlap_warning_for_deliberate_augmentation_is_expected_false_alarm():
    x = two_islands()
    y = np.roll(x, 8, axis=0)
    # Deliberately marking an augmented/moved mask as stable would be misuse.
    # The warning is a prompt to inspect the policy, not proof of data corruption.
    result = audit_component_retention(x, y, labels=[1], same_voxel_grid_verified=True)
    assert result['status'] == 'warning'


def test_numpy_label_ids_accepted():
    x = two_islands()
    result = audit_component_retention(x, x, labels=np.array([1], dtype=np.int64),
                                       same_voxel_grid_verified=True)
    assert result['status'] == 'pass'


@pytest.mark.parametrize('param, value', [
    ('min_component_voxels', 0),
    ('min_retained_fraction', 0),
    ('min_retained_fraction', 1.1),
    ('connectivity', 0),
    ('connectivity', 4),
])
def test_invalid_component_parameters_rejected(param, value):
    x = two_islands()
    with pytest.raises(ValueError):
        audit_component_retention(x, x, labels=[1], same_voxel_grid_verified=True, **{param: value})


def test_empty_and_noninteger_labels_rejected():
    x = two_islands()
    for classes in ([], [1.5], [True]):
        with pytest.raises(ValueError, match='labels'):
            audit_component_retention(x, x, labels=classes, same_voxel_grid_verified=True)
