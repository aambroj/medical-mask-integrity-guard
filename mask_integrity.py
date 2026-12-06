"""Independent safety checks for *categorical* segmentation masks.

This is a research prototype for machine-learning data pipelines, not a medical
product. It deliberately refuses to 'repair' masks by rounding their values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _integer_labels(values: Sequence[int], name: str) -> list[int]:
    result: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            value = int(value)
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must contain only integers")
        value = int(value)
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError(f"{name} must not be empty")
    return sorted(result)


def _validate_mask(mask: np.ndarray, name: str, tolerance: float) -> None:
    if mask.ndim < 2:
        raise ValueError(f"{name}: expected at least 2 spatial dimensions")
    if mask.size == 0:
        raise ValueError(f"{name}: empty array")
    if mask.dtype.kind not in "biuf":
        raise ValueError(f"{name}: real numeric or integer categorical array required")
    if mask.dtype.kind == "f":
        # Avoid an implicit float conversion of int64/uint64 IDs. Typical labels
        # are small; extremely large floating-point labels are not exact IDs.
        if np.any(~np.isfinite(mask)):
            if name == "before":
                raise ValueError("before: non-finite categorical labels")
        if name == "before":
            finite = np.isfinite(mask)
            if np.any(np.abs(mask[finite] - np.rint(mask[finite])) > tolerance):
                raise ValueError("before: fractional values are not categorical labels")


def audit_masks(
    before: np.ndarray,
    after: np.ndarray,
    *,
    allowed_labels: Sequence[int] | None = None,
    required_labels: Sequence[int] = (),
    background_label: int = 0,
    tolerance: float = 1e-6,
    require_same_shape: bool = False,
) -> dict[str, Any]:
    """Audit invariants of categorical masks before and after a transform.

    Parameters
    ----------
    before, after:
        2D/3D categorical segmentation masks. Shape changes are allowed unless
        ``require_same_shape`` is True. Multi-channel probability maps must not
        be used with this function.
    allowed_labels:
        Known class IDs. By default, infer from ``before``; that baseline MUST
        be validated separately as a correct annotation.
    required_labels:
        Class IDs that are required to remain in ``after``. All other class
        disappearances are warnings because cropping/downsampling may remove
        small structures legitimately.
    background_label:
        Label representing background for warning messages.
    tolerance:
        Absolute tolerance for floating-point categorical IDs. Kept small so
        interpolation is not silently rounded away.

    Returns a JSON-serializable report. No input arrays are modified.
    """
    if not 0 <= tolerance <= 1e-3:
        raise ValueError("tolerance must be between 0 and 1e-3")
    x, y = np.asarray(before), np.asarray(after)
    _validate_mask(x, "before", tolerance)
    _validate_mask(y, "after", tolerance)

    expected = (
        _integer_labels(allowed_labels, "allowed_labels")
        if allowed_labels is not None
        else _integer_labels([int(value) for value in np.unique(x)], "inferred labels")
    )
    required = _integer_labels(required_labels, "required_labels") if required_labels else []
    if set(required) - set(expected):
        raise ValueError("required_labels must be included in allowed_labels")

    def matches(arr: np.ndarray, value: int) -> np.ndarray:
        if arr.dtype.kind == "f":
            return np.isclose(arr, value, atol=tolerance, rtol=0.0, equal_nan=False)
        return arr == value

    if not np.all(np.logical_or.reduce([matches(x, v) for v in expected])):
        raise ValueError("before: values outside allowed_labels; fix reference labels first")

    issues: list[dict[str, Any]] = []

    def add(severity: str, code: str, message: str, count: int | None = None) -> None:
        issue: dict[str, Any] = {"severity": severity, "code": code, "message": message}
        if count is not None:
            issue["count"] = count
        issues.append(issue)

    if x.shape != y.shape:
        add("error" if require_same_shape else "warning", "SHAPE_CHANGED",
            "Shapes differ. Voxelwise overlap metrics are not valid without verified image geometry.")

    finite = np.isfinite(y) if y.dtype.kind == "f" else np.ones(y.shape, dtype=bool)
    nonfinite_count = int(np.count_nonzero(~finite))
    if nonfinite_count:
        add("error", "NONFINITE_VALUES", "NaN or infinity in transformed label map.", nonfinite_count)

    if y.dtype.kind == "f":
        finite_values = np.where(finite, y, 0)
        fractional = finite & (np.abs(finite_values - np.rint(finite_values)) > tolerance)
        fractional_count = int(np.count_nonzero(fractional))
        if fractional_count:
            add("error", "FRACTIONAL_LABELS", "Fractional values detected in a categorical mask.", fractional_count)

    recognized = np.zeros(y.shape, dtype=bool)
    counts_before: dict[str, int] = {}
    counts_after: dict[str, int] = {}
    for value in expected:
        label = str(value)
        counts_before[label] = int(np.count_nonzero(matches(x, value)))
        hit = matches(y, value)
        counts_after[label] = int(np.count_nonzero(hit))
        recognized |= hit

    unexpected = finite & ~recognized
    unexpected_count = int(np.count_nonzero(unexpected))
    if unexpected_count:
        # Values such as 0.5 may also appear in FRACTIONAL_LABELS. Both
        # checks are different invariants; do not sum their counts.
        add("error", "UNEXPECTED_LABEL_VALUES",
            "Transformed mask contains values outside the allowed label vocabulary.",
            unexpected_count)

    for value in expected:
        label = str(value)
        if value == background_label or counts_before[label] == 0 or counts_after[label] > 0:
            continue
        severity = "error" if value in required else "warning"
        add(severity, "CLASS_DISAPPEARED", f"Class {value} disappeared entirely from the output.")

    report = {
        "status": "fail" if any(z["severity"] == "error" for z in issues) else
                  "warning" if issues else "pass",
        "categorical_mask_only": True,
        "before_shape": list(x.shape),
        "after_shape": list(y.shape),
        "allowed_labels": expected,
        "required_labels": required,
        "before_counts_voxels": counts_before,
        "after_counts_voxels": counts_after,
        "issues": issues,
        "limitations": [
            "Does not establish anatomical accuracy, segmentation quality or patient safety.",
            "Does not verify image affine, voxel spacing, alignment or correct organ boundaries.",
            "Cannot detect spatially wrong masks when all labels remain allowed.",
            "Counts measure voxels, not physical volumes; changed sampling may change counts.",
            "Not appropriate for probability maps or intentionally soft labels.",
        ],
    }
    return report


def _parse_labels(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit categorical medical segmentation masks (.npy)")
    parser.add_argument("before", type=Path, help="Reference categorical label array (.npy)")
    parser.add_argument("after", type=Path, help="Post-transform categorical label array (.npy)")
    parser.add_argument("--allowed-labels", help="Comma-separated integer IDs; otherwise inferred from input")
    parser.add_argument("--required-labels", default="", help="Class IDs that must still exist in output")
    parser.add_argument("--require-same-shape", action="store_true")
    args = parser.parse_args(argv)
    if args.before.suffix != ".npy" or args.after.suffix != ".npy":
        parser.error("only .npy arrays are supported; no patient images required")
    try:
        result = audit_masks(
            np.load(args.before, mmap_mode="r", allow_pickle=False),
            np.load(args.after, mmap_mode="r", allow_pickle=False),
            allowed_labels=_parse_labels(args.allowed_labels) if args.allowed_labels else None,
            required_labels=_parse_labels(args.required_labels),
            require_same_shape=args.require_same_shape,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 2 if result["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
