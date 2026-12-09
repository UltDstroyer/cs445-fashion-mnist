# Model vs confidence: development-only early-exit comparison

The same five frozen CNNs and 2,000 development images per CNN are used for both methods. These images have already been inspected during development; this is a regression comparison, not a new independent estimate. No weights, thresholds or mixture settings were fitted here.

Baseline source is pinned to main commit `630ea314618d15c72aab7ff61063aaa52e224d3b`. Both scoring and confidence stopping call the code from main.

| Expected compute | Method | Classification accuracy | Macro-F1 | Actual compute | Mean exit | Earliest correct exit, common actions |
|---|---|---:|---:|---:|---:|---:|
| 40% | model | 90.74% | 0.9071 | 39.82% | 4.03 | 43.98% |
| 40% | confidence | 90.81% | 0.9079 | 39.48% | 3.93 | 51.25% |
| 40% | never_stop | 91.08% | 0.9107 | 100.00% | 10.00 | 0.05% |
| 40% | always_exit2 | 81.78% | 0.8148 | 21.43% | 2.00 | 85.60% |
| 60% | model | 91.09% | 0.9107 | 59.98% | 6.07 | 19.67% |
| 60% | confidence | 91.10% | 0.9109 | 59.28% | 5.95 | 24.36% |
| 60% | never_stop | 91.08% | 0.9107 | 100.00% | 10.00 | 0.05% |
| 60% | always_exit2 | 81.78% | 0.8148 | 21.43% | 2.00 | 85.60% |
| 80% | model | 91.10% | 0.9109 | 80.03% | 8.04 | 9.66% |
| 80% | confidence | 91.08% | 0.9107 | 79.77% | 8.02 | 3.10% |
| 80% | never_stop | 91.08% | 0.9107 | 100.00% | 10.00 | 0.05% |
| 80% | always_exit2 | 81.78% | 0.8148 | 21.43% | 2.00 | 85.60% |

## What exit-selection accuracy means

An earliest-correct match is counted only when at least one allowed exit is correct. Examples for which every allowed exit is wrong are excluded from this diagnostic. The common action set is exits 2–10; the model itself can choose only exits 2, 4, 6 and 10. Its available-action diagnostic therefore uses its own four exits and has a separate denominator.

| Expected compute | Model: earliest correct available exit | Always cheapest: same target | Uniform random: expected | Cost-aware oracle match |
|---|---:|---:|---:|---:|
| 40% | 45.91% | 86.01% | 25.00% | 44.14% |
| 60% | 20.94% | 86.01% | 25.00% | 20.03% |
| 80% | 10.52% | 86.01% | 25.00% | 16.51% |

The cost-aware oracle minimizes observed classification error plus the actual frozen policy penalty times compute. It excludes forced mixture endpoints. All oracle labels are diagnostics after routing and never enter inference. Predicting the exact cheapest correct exit is a stricter task than obtaining a correct clothing label. Always choosing exit 2 can score highly on the exact-exit diagnostic while losing classification accuracy.

## Correctness and execution checks

- Minimum exit 2; valid candidate exits; last-exit fallback; never-stop equals the final head.
- Main compute accounting plus the selector/probe work actually executed; fixed exits pay for their own head.
- Cached choices and classes match actual inference on every development reporting image for both methods.
- Paired wins, losses, overthinking errors, premature wrong exits and exit distributions are in the JSON.
- Actual inference checked on 60,000 seed/budget/method image executions.
- The guarded test suite uses synthetic arrays; official Fashion-MNIST test filenames are blocked before I/O.
- Official test access attempts during this comparison: 0.

Full counts and source/model/policy hashes: `comparison.json`. Flat metrics: `summary.csv`. Reproduce in a fresh output directory with `python compare_early_exit.py --out-dir results/early_exit_comparison`.
