"""Demonstrate independent value, physical-header and component checks."""

import json
import numpy as np

from medical_qa_gate import run_checks

x = np.zeros((24, 24, 24), dtype=np.uint8)
x[2:6, 2:6, 2:6] = 1
x[11:22, 11:22, 11:22] = 1
y = x.copy()
y[2:6, 2:6, 2:6] = 0  # one small region disappears but class 1 remains

img_aff = np.eye(4)
seg_aff = img_aff.copy()
seg_aff[2, 3] = 2.0  # 2 mm metadata displacement

result = run_checks(
    x, y,
    allowed_labels=[0, 1],
    image_spatial_shape=y.shape,
    image_affine=img_aff,
    mask_affine=seg_aff,
    component_labels=[1],
    unchanged_voxel_grid_confirmed=True,
)
print(json.dumps({
    "status": result["overall_status"],
    "per_check": {name: report["status"] for name, report in result["reports"].items()},
    "issue_codes": {name: [item["code"] for item in report.get("issues", [])]
                    for name, report in result["reports"].items()},
}, indent=2))
