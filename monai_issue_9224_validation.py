"""MONAI #9224 reproduction and QA integration (synthetic data only).

Run inside a Python environment with MONAI, PyTorch and NumPy installed.
This script is *NOT executed or validated against MONAI* in the supplied
research environment; it is an integration experiment, not evidence by itself.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from mask_integrity import audit_masks


def reproduce() -> dict:
    import monai
    from monai.data import MetaTensor
    from monai.transforms import Compose, Rotated, Spacingd, SpatialPadd

    label = torch.zeros((1, 64, 64, 64), dtype=torch.float32)
    label[:, 16:48, 16:48, 16:48] = 1.0
    reference = MetaTensor(label, affine=torch.eye(4))

    def transform(is_lazy: bool):
        return Compose([
            Spacingd("label", pixdim=1.3, mode="nearest"),
            Rotated("label", angle=(0.0, 0.0, 0.4), mode="nearest", keep_size=True),
            SpatialPadd("label", spatial_size=72),
        ], lazy=is_lazy)

    eager = transform(False)({"label": reference.clone()})["label"]
    lazy = transform(True)({"label": reference.clone()})["label"]
    eager_array = np.asarray(eager.detach().cpu().squeeze())
    lazy_array = np.asarray(lazy.detach().cpu().squeeze())

    # The original input volume and transformed volumes can have different
    # grid shapes; this is a label vocabulary check, NOT a Dice comparison.
    baseline = reference.detach().cpu().squeeze().numpy()
    eager_report = audit_masks(baseline, eager_array, allowed_labels=[0, 1])
    lazy_report = audit_masks(baseline, lazy_array, allowed_labels=[0, 1])
    return {
        "monai_version": monai.__version__,
        "eager_status": eager_report["status"],
        "lazy_status": lazy_report["status"],
        "eager_shape": list(eager_array.shape),
        "lazy_shape": list(lazy_array.shape),
        "eager_fractional_voxels": next((x["count"] for x in eager_report["issues"]
                                       if x["code"] == "FRACTIONAL_LABELS"), 0),
        "lazy_fractional_voxels": next((x["count"] for x in lazy_report["issues"]
                                      if x["code"] == "FRACTIONAL_LABELS"), 0),
        "lazy_issues": lazy_report["issues"],
        "not_clinically_validated": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent synthetic MONAI #9224 regression")
    parser.add_argument("--require-preserved-labels", action="store_true", help="Exit 2 if lazy output has invalid categorical values")
    args = parser.parse_args(argv)
    try:
        report = reproduce()
    except ImportError as exc:
        print(f"MONAI/torch dependencies missing: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 2 if args.require_preserved_labels and report["lazy_status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
