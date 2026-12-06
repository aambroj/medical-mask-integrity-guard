"""Conservative component-retention quality gate for aligned categorical masks.

Not a diagnostic or an automatic repair tool. ONLY compare arrays already known
(by an independent workflow) to use the exact same voxel grid.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.ndimage import generate_binary_structure, label


def audit_component_retention(
    before: np.ndarray,
    after: np.ndarray,
    *,
    labels: Sequence[int],
    same_voxel_grid_verified: bool = False,
    min_component_voxels: int = 1,
    min_retained_fraction: float = 0.01,
    connectivity: int = 1,
) -> dict[str, Any]:
    """Warn when an input connected component has insufficient same-label overlap.

    Pixelwise overlap is meaningful only if the caller separately VERIFIED that
    before/after describe the same voxel grid and that preserving spatial overlap
    is expected. It will legitimately warn on deliberate augmentation, cropping,
    reorientation, movement, or registration that changes voxel positions.
    """
    if not same_voxel_grid_verified:
        raise ValueError("same_voxel_grid_verified=True is required for component overlap checks")
    x, y = np.asarray(before), np.asarray(after)
    if x.ndim not in (2, 3) or x.shape != y.shape or x.size == 0:
        raise ValueError("before and after must be nonempty 2D/3D arrays on the exact same grid")
    for arr in (x, y):
        if arr.dtype.kind not in "biuf":
            raise ValueError("component comparison requires verified integer-valued masks")
        if arr.dtype.kind == "f":
            if not np.isfinite(arr).all() or np.any(np.abs(arr - np.rint(arr)) > 1e-6):
                raise ValueError("component comparison requires finite integer-valued masks")
    if type(min_component_voxels) is not int or min_component_voxels < 1:
        raise ValueError("min_component_voxels must be a positive integer")
    if not np.isfinite(min_retained_fraction) or not 0 < min_retained_fraction <= 1:
        raise ValueError("min_retained_fraction must lie within (0, 1]")
    if type(connectivity) is not int or not 1 <= connectivity <= x.ndim:
        raise ValueError("connectivity must be an integer in [1, ndim]")
    labels = list(labels)
    if len(labels) == 0 or any(not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)) for v in labels):
        raise ValueError("labels must be nonempty integer class IDs")

    structure = generate_binary_structure(x.ndim, connectivity)
    issues: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for value in dict.fromkeys(map(int, labels)):
        x_hit = np.isclose(x, value, atol=1e-6, rtol=0.0) if x.dtype.kind == "f" else (x == value)
        y_hit = np.isclose(y, value, atol=1e-6, rtol=0.0) if y.dtype.kind == "f" else (y == value)
        component_map, count = label(x_hit, structure=structure)
        # Two vectorized passes instead of scanning the entire volume for each
        # connected component: scalable to thousands of small regions.
        original_sizes = np.bincount(component_map.ravel(), minlength=count + 1)
        retained_sizes = np.bincount(
            component_map[y_hit].ravel(), minlength=count + 1
        )
        valid = np.flatnonzero(original_sizes[1:] >= min_component_voxels) + 1
        for component_id in valid:
            n = int(original_sizes[component_id])
            retained = int(retained_sizes[component_id])
            fraction = retained / n
            if fraction < min_retained_fraction:
                issues.append({
                    "severity": "warning",
                    "code": "REFERENCE_COMPONENT_LOW_OVERLAP",
                    "label": value,
                    "component_id": int(component_id),
                    "original_voxels": n,
                    "same_label_voxels_in_original_region": retained,
                    "retained_fraction": fraction,
                    "message": "A component has insufficient same-label overlap on the verified common grid.",
                })
        counts[str(value)] = len(valid)
    return {
        "status": "warning" if issues else "pass",
        "components_checked_by_label": counts,
        "min_component_voxels": min_component_voxels,
        "min_retained_fraction": min_retained_fraction,
        "issues": issues,
        "assumptions": [
            "Both masks have the same verified voxel grid and expected unchanged spatial correspondence.",
            "Class IDs in before and after have the same meaning.",
        ],
        "limitations": [
            "Low overlap is a quality flag, not proof of clinical damage or annotation corruption.",
            "Components may legitimately change under augmentation, registration or cropping.",
            "Does not detect errors inside retained components, merges, splits, or wrong patient labels.",
        ],
    }
