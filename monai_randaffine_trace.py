"""Inspect a synthetic RandAffined pending-operation trace without patient data.

Designed for MONAI #9224 independent diagnosis. All output is metadata-only.
"""

from __future__ import annotations

import json

import torch


def _summarize(value, depth=0):
    if depth > 4:
        return '<max-depth>'
    if isinstance(value, dict):
        return {str(k): _summarize(v, depth+1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_summarize(x, depth+1) for x in value[:5]]
    if hasattr(value, 'shape') and not isinstance(value, (str, bytes)):
        return {'type': type(value).__name__, 'shape': list(value.shape)}
    if hasattr(value, 'value') and not isinstance(value, (str, bytes)):
        return _summarize(value.value, depth+1)
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return type(value).__name__


def run():
    import monai
    from monai.data import MetaTensor
    from monai.transforms import RandAffined, Spacingd
    from monai.transforms.lazy.utils import kwargs_from_pending

    x = torch.zeros(1, 32, 32, 32)
    x[:, 8:24, 8:24, 8:24] = 1.0
    data = MetaTensor(x, affine=torch.eye(4))

    result = {'monai_version': monai.__version__, 'transforms': {}}
    for name, transform in [
        ('RandAffined', RandAffined('label', prob=1.0, rotate_range=(0, 0, 0.3), mode='nearest', lazy=True)),
        ('Spacingd', Spacingd('label', pixdim=1.3, mode='nearest', lazy=True)),
    ]:
        if hasattr(transform, 'set_random_state'):
            transform.set_random_state(seed=97)
        out = transform({'label': data.clone()})['label']
        pending = out.pending_operations
        result['transforms'][name] = {
            'pending_count': len(pending),
            'pending': [_summarize(p) for p in pending],
            'kwargs_from_pending': [_summarize(kwargs_from_pending(p)) for p in pending],
        }
    return result


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
