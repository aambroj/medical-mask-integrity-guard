"""Synthetic example: no patient images, no MONAI required."""
import json
import numpy as np
from scipy.ndimage import rotate
from mask_integrity import audit_masks

mask = np.zeros((64, 64, 64), dtype=np.uint8)
mask[16:48, 16:48, 16:48] = 1
mask[5:7, 5:7, 5:7] = 2
nearest = rotate(mask, 23.0, axes=(1, 2), order=0, reshape=False)
linear = rotate(mask.astype(float), 23.0, axes=(1, 2), order=1, reshape=False)

for name, transformed in [('nearest', nearest), ('linear', linear)]:
    report = audit_masks(mask, transformed, required_labels=[1])
    print(json.dumps({
        'run': name,
        'status': report['status'],
        'issues': [{k: v for k, v in i.items() if k != 'message'} for i in report['issues']],
        'class_counts': report['after_counts_voxels'],
    }, ensure_ascii=False))
