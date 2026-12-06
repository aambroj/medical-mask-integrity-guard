"""Research-only CLI combining value, metadata and optionally overlap checks.

Does not make medical or diagnostic decisions, fix labels, or upload data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mask_integrity import audit_masks
from geometry_integrity import audit_grid_alignment
from component_integrity import audit_component_retention


def _csv_ints(s: str) -> list[int]:
    return [int(z.strip()) for z in s.split(",") if z.strip()]


def _matrix(path: Path) -> np.ndarray:
    if path.suffix.lower() != '.json':
        raise ValueError(f'{path}: use a JSON 4x4 affine matrix')
    return np.asarray(json.loads(path.read_text(encoding='utf-8')))


def run_checks(before: np.ndarray, after: np.ndarray, *,
               allowed_labels: list[int] | None = None,
               required_labels: list[int] | None = None,
               image_spatial_shape: tuple[int, ...] | None = None,
               image_affine: np.ndarray | None = None,
               mask_affine: np.ndarray | None = None,
               component_labels: list[int] | None = None,
               unchanged_voxel_grid_confirmed: bool = False,
               component_min_retained: float = 0.01,
               tolerance_mm: float = 0.01) -> dict:
    """Return separate reports without conflating spatial and class-label checks."""
    values = audit_masks(before, after, allowed_labels=allowed_labels,
                         required_labels=required_labels or [],
                         require_same_shape=unchanged_voxel_grid_confirmed)
    results = {'categorical_values': values}
    if (image_spatial_shape is not None or image_affine is not None or mask_affine is not None):
        if image_spatial_shape is None or image_affine is None or mask_affine is None:
            raise ValueError('image_spatial_shape, image_affine and mask_affine must all be supplied for alignment')
        # The checked mask is the post-transform mask. If a single explicit
        # singleton channel dimension exists, remove it for spatial metadata.
        mask_shape = tuple(after.shape[1:]) if after.ndim == 4 and after.shape[0] == 1 else after.shape
        results['image_mask_grid'] = audit_grid_alignment(image_spatial_shape,
                                                            mask_shape, image_affine,
                                                            mask_affine, tolerance_mm=tolerance_mm)
    if component_labels is not None:
        if values['status'] == 'fail':
            # Never run voxelwise overlap checks on non-categorical output.
            results['component_retention'] = {'status': 'not_run',
                                              'reason': 'Categorical integrity failed; component checks require valid integer masks.'}
        else:
            results['component_retention'] = audit_component_retention(
                before, after, labels=component_labels,
                same_voxel_grid_verified=unchanged_voxel_grid_confirmed,
                min_retained_fraction=component_min_retained)
    statuses = [r['status'] for r in results.values()]
    return {
        'overall_status': 'fail' if 'fail' in statuses else
                          'warning' if 'warning' in statuses else 'pass',
        'verification_scope': list(results),
        'checks_not_performed': [name for name in ('image_mask_grid', 'component_retention')
                                 if name not in results],
        'status_meaning': 'Overall status covers only the checks actually performed; it is not medical clearance.',
        'reports': results,
        'not_a_medical_device': True,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Research QA for categorical segmentation masks')
    p.add_argument('before', type=Path, help='Pre-transform .npy mask')
    p.add_argument('after', type=Path, help='Post-transform .npy mask')
    p.add_argument('--allowed-labels', help='Comma-separated allowed label IDs')
    p.add_argument('--required-labels', default='', help='Classes required in output')
    p.add_argument('--image-spatial-shape', help='Post-transform image 2D/3D shape, comma-separated')
    p.add_argument('--image-affine', type=Path, help='Post-transform image affine 4x4 JSON, in RAS+ mm')
    p.add_argument('--mask-affine', type=Path, help='Post-transform mask affine 4x4 JSON, in RAS+ mm')
    p.add_argument('--tolerance-mm', type=float, default=0.01)
    p.add_argument('--component-labels', help='Comma-separated classes to compare for components')
    p.add_argument('--confirm-unchanged-voxel-grid', action='store_true',
                   help='Assert before/after are voxelwise registered and expected not to move; required for component checks')
    p.add_argument('--component-min-retained', type=float, default=0.01)
    p.add_argument('--fail-on-warning', action='store_true')
    args = p.parse_args(argv)
    try:
        if args.before.suffix.lower() != '.npy' or args.after.suffix.lower() != '.npy':
            raise ValueError('Only .npy files are accepted (allow_pickle=False)')
        if args.component_labels and not args.confirm_unchanged_voxel_grid:
            raise ValueError('Component overlap requires --confirm-unchanged-voxel-grid')
        result = run_checks(
            np.load(args.before, mmap_mode='r', allow_pickle=False),
            np.load(args.after, mmap_mode='r', allow_pickle=False),
            allowed_labels=_csv_ints(args.allowed_labels) if args.allowed_labels else None,
            required_labels=_csv_ints(args.required_labels),
            image_spatial_shape=tuple(_csv_ints(args.image_spatial_shape)) if args.image_spatial_shape else None,
            image_affine=_matrix(args.image_affine) if args.image_affine else None,
            mask_affine=_matrix(args.mask_affine) if args.mask_affine else None,
            tolerance_mm=args.tolerance_mm,
            component_labels=_csv_ints(args.component_labels) if args.component_labels else None,
            unchanged_voxel_grid_confirmed=args.confirm_unchanged_voxel_grid,
            component_min_retained=args.component_min_retained,
        )
    except (ValueError, OSError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 2 if result['overall_status'] == 'fail' or (
        result['overall_status'] == 'warning' and args.fail_on_warning
    ) else 0


if __name__ == '__main__':
    raise SystemExit(main())
