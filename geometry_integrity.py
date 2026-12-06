"""Independent physical-grid alignment checks for medical image and categorical mask.

Research quality control, not a medical device or anatomical registration check.
All affines MUST use the same physical world coordinate convention and distance unit.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Sequence

import numpy as np


def _spatial_shape(value: Sequence[int], name: str) -> tuple[int, ...]:
    shape = tuple(value)
    if len(shape) not in (2, 3) or any(type(n) not in (int, np.int32, np.int64) or n < 1 for n in shape):
        raise ValueError(f"{name} must be a positive 2D/3D spatial shape")
    return shape


def _affine(value: np.ndarray, name: str) -> np.ndarray:
    try:
        mat = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: expected a real numeric affine") from exc
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"{name}: expected a finite 4x4 homogeneous affine")
    if not np.allclose(mat[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError(f"{name}: malformed homogeneous row")
    if abs(float(np.linalg.det(mat[:3, :3]))) < 1e-12:
        raise ValueError(f"{name}: singular or near-singular voxel-to-world mapping")
    return mat


def _grid_corners(shape: tuple[int, ...]) -> np.ndarray:
    """All voxel-center corners including farthest centers in index coordinates."""
    coords = list(product(*((0, d - 1) for d in shape)))
    xyz = np.zeros((len(coords), 4), dtype=np.float64)
    xyz[:, :len(shape)] = np.asarray(coords, dtype=np.float64)
    xyz[:, 3] = 1.0
    return xyz


def audit_grid_alignment(
    image_shape: Sequence[int],
    mask_shape: Sequence[int],
    image_affine: np.ndarray,
    mask_affine: np.ndarray,
    *,
    tolerance_mm: float = 0.01,
) -> dict[str, Any]:
    """Check *declared* image/mask voxel grids match in physical coordinates.

    This is appropriate only when image and mask are SUPPOSED to share a voxel
    grid and both affines use the same world axes (e.g. RAS+/RAS+) and mm units.
    It cannot detect shifted array values if metadata is unchanged, nor assess
    whether an annotation corresponds to the correct patient/anatomy.
    """
    if not np.isfinite(tolerance_mm) or tolerance_mm < 0:
        raise ValueError("tolerance_mm must be nonnegative and finite")
    im_shape = _spatial_shape(image_shape, "image_shape")
    seg_shape = _spatial_shape(mask_shape, "mask_shape")
    if len(im_shape) != len(seg_shape):
        raise ValueError("image/mask spatial dimensions must match")
    im_aff = _affine(image_affine, "image_affine")
    seg_aff = _affine(mask_affine, "mask_affine")

    # Compare voxel centers over the grid. For affine maps their maximum
    # separation occurs at a vertex of the common index-domain box.
    common_shape = tuple(min(i, j) for i, j in zip(im_shape, seg_shape))
    corners = _grid_corners(common_shape)
    delta = (im_aff @ corners.T - seg_aff @ corners.T).T[:, :3]
    max_delta_mm = float(np.linalg.norm(delta, axis=1).max())
    issues: list[dict[str, Any]] = []
    if im_shape != seg_shape:
        issues.append({
            "code": "IMAGE_MASK_SHAPE_MISMATCH", "severity": "error",
            "message": "Image and mask are expected to share one voxel grid but spatial shapes differ.",
        })
    if max_delta_mm > tolerance_mm:
        issues.append({
            "code": "IMAGE_MASK_AFFINE_MISMATCH", "severity": "error",
            "message": "Image and mask voxel centers do not map to the same physical locations.",
            "max_corner_separation_mm": max_delta_mm,
        })
    return {
        "status": "fail" if issues else "pass",
        "image_shape": list(im_shape),
        "mask_shape": list(seg_shape),
        "image_spacing_mm": np.linalg.norm(im_aff[:3, :len(im_shape)], axis=0).tolist(),
        "mask_spacing_mm": np.linalg.norm(seg_aff[:3, :len(seg_shape)], axis=0).tolist(),
        "max_corner_separation_mm": max_delta_mm,
        "tolerance_mm": tolerance_mm,
        "issues": issues,
        "assumptions": [
            "The image and mask are expected to occupy the same voxel grid.",
            "Both affines use the same world coordinate convention and millimeter units.",
        ],
        "limitations": [
            "Cannot detect spatially wrong array contents with correct-looking metadata.",
            "Cannot verify patient identity, anatomical correctness, nonlinear warps, or registration.",
            "Does not resolve inconsistent NIfTI qform/sform; choose and validate header source first.",
        ],
    }
