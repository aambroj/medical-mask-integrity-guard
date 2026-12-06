# Independent regression evidence for MONAI #9224

**Date:** 2026-12-06. **Data:** synthetic (no patients). **Purpose:** research QA, not medical validation or a clinical safety claim.

## Exact reproducibility

- [Original 64³ pipeline on MONAI release and dev](https://github.com/aambroj/medical-mask-integrity-guard/actions/runs/47653990147)
- [Original pipeline against PR #9164 and PR #9269](https://github.com/aambroj/medical-mask-integrity-guard/actions/runs/47654153537)
- [Ten-case synthetic extension against release/dev](https://github.com/aambroj/medical-mask-integrity-guard/actions/runs/47654328161)
- [Ten-case synthetic extension against both PR candidates](https://github.com/aambroj/medical-mask-integrity-guard/actions/runs/47654328177)

Source: ``monai_issue_9224_validation.py`` and ``monai_lazy_pipeline_matrix.py``. Workflows pin exact candidate commits and upload JSON artifacts and dependency versions.

## Original 64³ experiment

We applied a categorical 0/1 segmentation through ``Spacingd -> Rotated -> SpatialPadd`` using nearest-neighbor mode, with MONAI eager vs lazy execution. We counted output voxels with fractional class values.

| MONAI snapshot | Eager fractional voxels | Lazy fractional voxels |
|---|---:|---:|
| Release 1.6.2 | 0 | 2,469 |
| dev (1.6.2+28.gf300d3d) | 0 | 2,469 |
| PR #9164 at 12184ff6b950c2a586f6740f27b2a29148bef8ad | 0 | 0 |
| PR #9269 at 5139f7d7b555f31e8093030d35aec7a80e8b77d4 | 0 | 0 |

## Additional 3D experiments

These are ten separate all-nearest label pipelines on a 32³ synthetic volume with labels 0,1,2. A nonzero value is the number of fractional voxels in the resulting categorical label map. All eager runs had zero fractional voxels. Shape-change warnings are expected when spatial dimensions are modified; they are not classified as interpolation failures.

| Transform sequence | MONAI 1.6.2 lazy | PR #9164 lazy | PR #9269 lazy |
|---|---:|---:|---:|
| Spacingd | 873 | 0 | 0 |
| Spacingd, SpatialPadd | 873 | 0 | 0 |
| Rotated, SpatialPadd | 1,104 | 0 | 0 |
| Spacingd, Rotated, SpatialPadd | 791 | 0 | 0 |
| SpatialPadd, Spacingd | 554 | 0 | 0 |
| Spacingd, CenterSpatialCropd | 2,409 | 0 | 0 |
| Resized | 3,930 | 0 | 0 |
| Zoomd | 2,231 | 0 | 0 |
| **RandAffined (prob=1.0, rotate_range=(0,0,0.3), mode='nearest')** | **1,042** | **1,042** | **1,042** |
| Spacingd and SpatialPadd with image='bilinear', label='nearest' | 873 | 0 | 0 |

The unchanged RandAffined failure suggests that the two proposed fixes do not cover every way MONAI records requested interpolation modes. This is a regression observation, **not yet a fully verified diagnosis of the metadata path**.

## Limitations

1. These were synthetic, CPU, GitHub-hosted tests of pinned source snapshots. They are **not patient-level, clinical, GPU, all-platform or full-MONAI-suite validation**.
2. Categorical integrity is necessary for nearest-neighbor segmentation processing, but not sufficient for geometric or anatomical correctness.
3. Lazy and eager output voxels may legitimately differ due to transform fusion and resampling semantics, even when both remain categorical. We did not require pixelwise equality.
4. Fractional voxel counts are observed properties of the specific datasets and seeds in the scripts, not population statistics.
5. The fixes' authors and maintainers have their own integration requirements. This project does not claim either PR is ready to merge.

Please cite exact run, commit and case when reusing the evidence.
