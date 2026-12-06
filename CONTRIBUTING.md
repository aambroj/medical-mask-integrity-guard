# Contributing to Medical Mask Integrity Guard

This repository is an **experimental, synthetic-data-only research tool**. It is not a medical device, a diagnostic system, or a substitute for clinical or data-governance review.

## Before opening an issue or pull request

- Use the smallest reproducible **synthetic** input. Do not upload patient images, DICOM/NIfTI scans from clinical systems, private datasets, direct identifiers, or sensitive medical metadata.
- Report the input label vocabulary, expected output vocabulary, interpolation mode, array shape/dtype, and exact transformation sequence.
- State separately whether physical-space metadata and voxelwise correspondence have been independently verified. Do **not** infer anatomical alignment from equal shapes or equal arrays of class IDs.
- Explain expected warnings and possible false positives, especially after rotations, cropping, registration, downsampling or changes of voxel grid.
- Include a test that fails before and passes after a proposed fix. Run: python -m pytest -q tests/
- Avoid automatic rounding/relabeling of fractional values: detect and report before any decision to repair data.
- Cite any upstream MONAI issue or PR. For MONAI #9224, coordinate with existing fixes #9164 and #9269 instead of duplicating them.
- Disclose AI-assisted work as required by the target project's contribution guidelines. Every numerical or clinical claim must be traceable to executed tests or published evidence.

## Scope of current checks

The categorical-value gate checks values, not anatomical accuracy. The affine gate checks **declared** grids under a shared world-coordinate convention. The component-overlap gate is only meaningful for independently verified, stable voxel correspondence. The optional MONAI reproducer uses an artificial volume and must be run independently to support a MONAI claim.

A passing report is **not** proof of clinical correctness or patient safety.

## License

Contributions are made under Apache License 2.0. Add no copyrighted patient or proprietary third-party data without explicit authorization and compatible rights.
