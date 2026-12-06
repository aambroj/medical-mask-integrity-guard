# Medical Mask Integrity Guard — research quality-control prototype

Version: `0.2.0` (6 December 2026). Synthetic data only. **Not a medical device**, diagnostic algorithm, approved clinical software, or verified MONAI patch.

## Why

Categorical segmentation masks (e.g. background=0, organ=1, lesion=2) must not silently acquire fractional or previously unrecognized label values during data preparation. This can occur when a transform unexpectedly resamples segmentation labels with linear interpolation instead of nearest-neighbor interpolation. The defect reported in [MONAI #9224](https://github.com/Project-MONAI/MONAI/issues/9224) already has competing open fix PRs [#9164](https://github.com/Project-MONAI/MONAI/pull/9164) and [#9269](https://github.com/Project-MONAI/MONAI/pull/9269). This project is **independent QA**, not a duplicate fix or claim of a previously unsolved clinical problem.

## Quality gates

| Check | Script | Invariant / limitations |
|---|---|---|
| Categorical label integrity | `mask_integrity.py` | NaN/Inf, fractional/out-of-vocabulary classes, disappearance of an entire class, shape warnings |
| Metadata grid alignment | `geometry_integrity.py` | Image/mask declared voxel grids must have matching shapes and physical locations; **same world convention and millimeter units assumed** |
| Component retention | `component_integrity.py` | Find input connected components with little same-label overlap after processing; only when **the exact voxel grid and stable spatial correspondence have been verified** |
| Combined CLI | `medical_qa_gate.py` | One JSON report with separate categories and a configurable warning exit code |
| MONAI reproducer | `monai_issue_9224_validation.py` | Synthetic `Spacingd -> Rotated -> SpatialPadd` eager/lazy comparison; **requires separate MONAI installation** and is **not locally executed** |

Never autocorrect corrupted labels by rounding, silently discard reports, or use these reports to make clinical decisions.

## Install and test

Python 3.10+ and `numpy`, `scipy`. `pytest` for tests; `torch` for the optional PyTorch test; `monai` only for the MONAI-specific reproducibility script. Integral-valued `float32`/`float64` categorical labels are supported by the component guard after validation; probability maps are rejected.

```bash
python -m pip install numpy scipy pytest
python -m pytest -q tests/
python demo.py
python demo_extended.py
python generate_examples.py  # writes synthetic example_*.npy files in the current folder
```

### Value integrity from `.npy` arrays

Generate the synthetic input arrays first with `python generate_examples.py`. These samples are intentionally artificial and contain no patient information.

```bash
python medical_qa_gate.py example_before.npy example_after_bad.npy --allowed-labels 0,1,2 --required-labels 1 --fail-on-warning
```

Exit code `2` means failure (or any warning under `--fail-on-warning`); `0` means no blocking findings. JSON always reports `verification_scope` and `checks_not_performed` so that a `pass` cannot be confused with a full safety certification. If `0` is returned, **that does not imply correctness or clinical safety**.

### Check image/mask metadata grid alignment

Create two JSON files each containing the voxel-to-world 4x4 affine matrix, **with both in the same RAS+ coordinate system and millimeters**, for example:

```json
[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
```

```bash
python medical_qa_gate.py before.npy after.npy --image-spatial-shape 64,64,64 --image-affine image_affine.json --mask-affine mask_affine.json
```

Spatial metadata must be obtained from a trusted image reader/metadata source. **Do not assume DICOM LPS and NIfTI RAS+ are interchangeable.** NIfTI can store qform/sform and the caller must first resolve and validate the chosen affine. A matching affine cannot detect shifted array contents, incorrect anatomy, or a mislabeled patient.

### Track components that might disappear

```bash
python medical_qa_gate.py before.npy after.npy --component-labels 1,2 --confirm-unchanged-voxel-grid --fail-on-warning
```

Only use `--confirm-unchanged-voxel-grid` if independent checks establish that both volumes are voxelwise registered and that positions **should** remain stable. This is generally **not** valid for arbitrary rotation, translation, cropping or resampling augmentations. A warning indicates a need for review, not proof that a lesion was lost or that a medical error occurred. `min_retained_fraction` and `min_component_voxels` are configurable in the Python API.

### MONAI #9224 reproduction (requires MONAI, not run here)

```bash
python monai_issue_9224_validation.py --require-preserved-labels
```

The script uses only a synthetic cube. Compare released MONAI, current `dev`, and PR branches in **separate environments**. Do not equate MONAI's eager/lazy voxel arrays directly if their fused-transform sampling differs; only categorical vocabulary invariants are asserted.

## Independent evidence, 6 December 2026

- 80 tests passed locally with Python, pytest, SciPy, NumPy and available PyTorch. GitHub Actions also passed its Python 3.11/3.12/3.13 matrix (optional PyTorch test may be skipped there). No patient data were used.
- 3D SciPy linear interpolation produced 3,968 fractional values; nearest-neighbor produced none in the tested setup.
- 3D PyTorch bilinear resampling produced 1,024 fractional values; nearest-neighbor produced none in the tested setup.
- A small connected component disappeared while another component of the same class remained. The original vocabulary guard correctly returned `pass`, and the optional component-overlap guard raised a `warning` on the **explicitly verified common grid**.
- Image/mask affines with identical array shape but 2 mm positional offset triggered an alignment error.
- Tests explicitly document false negatives: a shifted mask can preserve both class IDs and plausible metadata; neither vocabulary integrity nor metadata equality proves anatomical alignment.


### MONAI #9224 GitHub Actions evidence (6 December 2026)

The same synthetic Spacingd -> Rotated -> SpatialPadd case was executed using the released MONAI 1.6.2, MONAI dev (1.6.2+28.gf300d3d), and pinned heads of the two proposed fixes:

| MONAI snapshot | Fractional voxels, eager | Fractional voxels, lazy |
|---|---:|---:|
| Release 1.6.2 | 0 | 2,469 |
| dev (1.6.2+28.gf300d3d) | 0 | 2,469 |
| PR #9164 (12184ff6) | 0 | 0 |
| PR #9269 (5139f7d) | 0 | 0 |

Reproducible CI runs: [release/dev](https://github.com/aambroj/medical-mask-integrity-guard/actions/runs/47653990147) and [PR snapshots](https://github.com/aambroj/medical-mask-integrity-guard/actions/runs/47654153537). The eager pipeline reported a warning because resampling legitimately changed its output shape; no fractional labels were observed. A passing result means only that this synthetic categorical-value invariant held in this test, **not** that all lazy pipeline semantics are correct or that either PR is ready to merge.

## Open limitations and validation required

- No patient data, pathology labels, outcome measures, radiologist review, clinical validation, regulatory testing or prospective safety evidence.
- Direct synthetic MONAI validation was performed in isolated GitHub Actions runners, not in the local development environment. The original pipeline produced 2,469 fractional voxels on MONAI 1.6.2 and dev; both open PR snapshots #9164 and #9269 reduced the count to zero in that one case. Full MONAI regression and patient-level validation remain unperformed.
- Not a validator for probability maps, soft labels, multi-channel one-hot tensors, deformable/nonlinear maps or patient identity.
- Geometry checks assume matching physical coordinate conventions and units; reading raw DICOM/NIfTI metadata needs specialized format handling.
- Connected-component overlap should **not** be inferred from class counts or metadata equality alone; it requires validated stable grid correspondence and a transform for which spatial overlap is expected.
- Pixel counts are not physical lesion volumes. Any clinical use requires qualified expert review and independent datasets.

### Contribution policy

Do not submit a third MONAI patch that duplicates #9164 / #9269. First use the standalone MONAI reproducer in an actual MONAI installation, compare against open PRs, and report **only confirmed, new gaps** to the existing authors. A self-contained QA tool may be published as a separate OSS repository once tests, documentation and dependency/license policy are reviewed.

Sources: [MONAI lazy resampling](https://monai.readthedocs.io/en/stable/lazy_resampling.html), [NiBabel NIfTI affines](https://nipy.org/nibabel/nifti_images.html), [NIfTI orientation FAQ](https://nifti.nimh.nih.gov/nifti-1/documentation/faq/).

## License

Apache License 2.0 (file `LICENSE`). This is open-source research software supplied without any clinical-use warranty.