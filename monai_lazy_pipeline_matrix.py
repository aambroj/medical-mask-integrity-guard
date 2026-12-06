"""Independent, synthetic categorical-label checks across MONAI lazy pipelines.

This exploratory matrix reports observations rather than claiming universal
correctness. Requires MONAI and PyTorch; no patient images or clinical data.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from mask_integrity import audit_masks


def run() -> dict[str, Any]:
    import monai
    from monai.data import MetaTensor
    from monai.transforms import (
        CenterSpatialCropd, Compose, RandAffined, Resized, Rotated,
        Spacingd, SpatialPadd, Zoomd,
    )

    reference = torch.zeros((1, 32, 32, 32), dtype=torch.float32)
    reference[:, 8:24, 8:24, 8:24] = 1.0
    reference[:, 3:5, 3:5, 3:5] = 2.0

    def cases():
        return {
            'spacing': lambda: [Spacingd('label', pixdim=1.3, mode='nearest')],
            'spacing_pad': lambda: [Spacingd('label', pixdim=1.3, mode='nearest'),
                                    SpatialPadd('label', spatial_size=40)],
            'rotate_pad': lambda: [Rotated('label', angle=(0.0, 0.0, 0.3), mode='nearest'),
                                   SpatialPadd('label', spatial_size=40)],
            'spacing_rotate_pad': lambda: [Spacingd('label', pixdim=1.2, mode='nearest'),
                                           Rotated('label', angle=(0.0, 0.0, 0.3), mode='nearest'),
                                           SpatialPadd('label', spatial_size=40)],
            'pad_spacing': lambda: [SpatialPadd('label', spatial_size=40),
                                    Spacingd('label', pixdim=1.2, mode='nearest')],
            'spacing_crop': lambda: [Spacingd('label', pixdim=0.8, mode='nearest'),
                                     CenterSpatialCropd('label', roi_size=30)],
            'resize': lambda: [Resized('label', spatial_size=(36, 36, 36), mode='nearest')],
            'zoom': lambda: [Zoomd('label', zoom=1.2, mode='nearest')],
            'random_affine': lambda: [RandAffined('label', prob=1.0,
                                                 rotate_range=(0, 0, 0.3), mode='nearest')],
            'multikey_spacing_pad': lambda: [
                Spacingd(('image', 'label'), pixdim=1.3, mode=('bilinear', 'nearest')),
                SpatialPadd(('image', 'label'), spatial_size=40),
            ],
        }

    results = []
    for name, transforms in cases().items():
        observed = {'case': name}
        for lazy in (False, True):
            mode = 'lazy' if lazy else 'eager'
            data = {'label': MetaTensor(reference.clone(), affine=torch.eye(4))}
            if name == 'multikey_spacing_pad':
                data['image'] = MetaTensor(reference.clone(), affine=torch.eye(4))
            try:
                pipe = Compose(transforms(), lazy=lazy)
                pipe.set_random_state(seed=97)
                output = pipe(data)['label'].detach().cpu().squeeze().numpy()
                audit = audit_masks(reference[0].numpy(), output,
                                    allowed_labels=[0, 1, 2])
                observed[mode] = {
                    'status': audit['status'],
                    'shape': list(output.shape),
                    'fractional_voxels': next(
                        (v['count'] for v in audit['issues'] if v['code'] == 'FRACTIONAL_LABELS'), 0),
                    'issue_codes': [v['code'] for v in audit['issues']],
                }
            except Exception as exc:
                observed[mode] = {'status': 'execution_error',
                                  'error_type': type(exc).__name__,
                                  'error': str(exc)[:700]}
        results.append(observed)
    return {
        'monai_version': monai.__version__,
        'torch_version': torch.__version__,
        'all_cases_request_nearest_for_labels': True,
        'results': results,
        'not_clinically_validated': True,
    }


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, ensure_ascii=False))
