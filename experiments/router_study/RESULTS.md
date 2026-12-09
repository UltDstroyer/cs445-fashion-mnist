# Neural exit-selector ablations

Five CNN seeds; the same 2,000 reporting images per seed. These are exploratory training-corpus holdout results. The official test set was not evaluated. SD is across model seeds, not a confidence interval over images.

## 40% expected-compute target

| Method | Macro-F1 mean (SD) | Actual compute | F1 difference vs confidence (SD) | Passes criterion |
|---|---:|---:|---:|---|
| baseline | 0.9028 (0.0050) | 39.68% | -0.0051 (0.0046) | no |
| objective | 0.8926 (0.0097) | 39.76% | -0.0152 (0.0072) | no |
| history | 0.9017 (0.0057) | 39.31% | -0.0062 (0.0048) | no |
| fewer_exits | 0.9009 (0.0048) | 39.45% | -0.0070 (0.0041) | no |
| more_data | 0.9068 (0.0061) | 39.81% | -0.0010 (0.0037) | no |
| combined | 0.8975 (0.0081) | 39.89% | -0.0104 (0.0076) | no |
| confidence | 0.9079 (0.0036) | 39.48% | +0.0000 (0.0000) | no |
| fixed | 0.8973 (0.0087) | 39.97% | -0.0106 (0.0057) | no |

## 60% expected-compute target

| Method | Macro-F1 mean (SD) | Actual compute | F1 difference vs confidence (SD) | Passes criterion |
|---|---:|---:|---:|---|
| baseline | 0.9062 (0.0055) | 59.61% | -0.0048 (0.0036) | no |
| objective | 0.9049 (0.0058) | 59.79% | -0.0060 (0.0033) | no |
| history | 0.9057 (0.0058) | 59.69% | -0.0052 (0.0038) | no |
| fewer_exits | 0.9055 (0.0057) | 59.67% | -0.0054 (0.0031) | no |
| more_data | 0.9087 (0.0049) | 59.89% | -0.0022 (0.0021) | no |
| combined | 0.9066 (0.0057) | 59.94% | -0.0044 (0.0029) | no |
| confidence | 0.9109 (0.0032) | 59.28% | +0.0000 (0.0000) | no |
| fixed | 0.9102 (0.0048) | 60.01% | -0.0008 (0.0019) | no |

## 80% expected-compute target

| Method | Macro-F1 mean (SD) | Actual compute | F1 difference vs confidence (SD) | Passes criterion |
|---|---:|---:|---:|---|
| baseline | 0.9073 (0.0036) | 79.96% | -0.0035 (0.0016) | no |
| objective | 0.9084 (0.0048) | 79.68% | -0.0024 (0.0020) | no |
| history | 0.9074 (0.0056) | 79.92% | -0.0034 (0.0032) | no |
| fewer_exits | 0.9077 (0.0055) | 79.85% | -0.0030 (0.0029) | no |
| more_data | 0.9097 (0.0036) | 80.25% | -0.0010 (0.0012) | no |
| combined | 0.9092 (0.0041) | 79.99% | -0.0016 (0.0011) | no |
| confidence | 0.9107 (0.0032) | 79.77% | +0.0000 (0.0000) | no |
| fixed | 0.9120 (0.0016) | 80.02% | +0.0013 (0.0020) | no |

Success is defined at the primary 60% target: mean paired gain at least 0.001 and larger than its across-seed SD, with mean compute no more than confidence plus 0.01. Flags at other budgets are secondary diagnostics. The criterion is descriptive; it does not correct for multiple comparisons.

Each image executes one sampled policy. Macro-F1 comes from its actual selected class; no F1 interpolation is used. Expected compute was matched on tuning data; actual reporting compute is shown above.

![Primary comparison](primary_comparison.png)

Neural variants passing at 60%: none.
Conditional boosting fallback required: yes.

Execution checks: 90 frozen seed/method/budget combinations; 11,520 image executions matched cached exit choices and classes.

Source data: `neural_report.json`. Rebuild with `python build_router_study_report.py`.
