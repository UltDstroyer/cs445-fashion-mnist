# Staged boosted exit selection

Five CNN seeds; the same 2,000 reporting images per seed. These are exploratory training-corpus holdout results. The official test set was not evaluated. SD is across model seeds, not a confidence interval over images.

## 40% expected-compute target

| Method | Macro-F1 mean (SD) | Actual compute | F1 difference vs confidence (SD) | Passes criterion |
|---|---:|---:|---:|---|
| constant | 0.8955 (0.0073) | 40.05% | -0.0123 (0.0043) | no |
| stumps_20 | 0.8992 (0.0063) | 39.94% | -0.0086 (0.0046) | no |
| shallow_50 | 0.9066 (0.0061) | 39.76% | -0.0013 (0.0036) | no |
| deeper_100 | 0.9071 (0.0056) | 39.82% | -0.0007 (0.0034) | no |
| confidence | 0.9079 (0.0036) | 39.48% | +0.0000 (0.0000) | no |

## 60% expected-compute target

| Method | Macro-F1 mean (SD) | Actual compute | F1 difference vs confidence (SD) | Passes criterion |
|---|---:|---:|---:|---|
| constant | 0.9102 (0.0049) | 60.09% | -0.0007 (0.0025) | no |
| stumps_20 | 0.9099 (0.0052) | 60.01% | -0.0010 (0.0030) | no |
| shallow_50 | 0.9105 (0.0045) | 59.70% | -0.0005 (0.0016) | no |
| deeper_100 | 0.9107 (0.0040) | 59.98% | -0.0002 (0.0012) | no |
| confidence | 0.9109 (0.0032) | 59.28% | +0.0000 (0.0000) | no |

## 80% expected-compute target

| Method | Macro-F1 mean (SD) | Actual compute | F1 difference vs confidence (SD) | Passes criterion |
|---|---:|---:|---:|---|
| constant | 0.9097 (0.0035) | 79.89% | -0.0011 (0.0018) | no |
| stumps_20 | 0.9101 (0.0033) | 80.12% | -0.0006 (0.0018) | no |
| shallow_50 | 0.9106 (0.0036) | 80.00% | -0.0001 (0.0010) | no |
| deeper_100 | 0.9109 (0.0027) | 80.03% | +0.0001 (0.0016) | no |
| confidence | 0.9107 (0.0032) | 79.77% | +0.0000 (0.0000) | no |

Success is defined at the primary 60% target: mean paired gain at least 0.001 and larger than its across-seed SD, with mean compute no more than confidence plus 0.01. Flags at other budgets are secondary diagnostics. The criterion is descriptive; it does not correct for multiple comparisons.

Each image executes one sampled policy. Macro-F1 comes from its actual selected class; no F1 interpolation is used. Expected compute was matched on tuning data; actual reporting compute is shown above.

![Primary comparison](primary_comparison.png)

Boosting starts from a constant exit-error reference and adds residual trees. Tree branch comparisons are excluded from MAC fractions and explicitly reported in the JSON; each residual update contributes one MAC per candidate and tree.

## Measured CPU latency at 60%

Mean of five seeds and three timing repeats, 32 images per seed, one image at a time. This times the current Python/NumPy/PyTorch implementation and is not a hardware-independent result.

| Stage | Boosted ms/image | Paired confidence ms/image |
|---|---:|---:|
| constant | 0.770 | 1.067 |
| stumps_20 | 1.099 | 1.005 |
| shallow_50 | 1.975 | 0.988 |
| deeper_100 | 4.290 | 1.042 |

Execution checks: 60 frozen seed/method/budget combinations; 7,680 image executions matched cached exit choices and classes.

Source data: `boosted_report.json`. Rebuild with `python build_router_study_report.py`.
