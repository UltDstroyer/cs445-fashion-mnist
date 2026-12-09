# Earlier near-best exits, without filling the compute budget

The CNNs and 100-tree error predictors are unchanged. The new rule chooses the earliest candidate whose predicted error is within epsilon of the best predicted error. Epsilon is in error-probability units: 0.01 means one percentage point.

For each seed and compute ceiling, epsilon, the old cost penalty and the confidence threshold are selected using only the 2,000 tuning images. Each uses the best tuning macro-F1 among actual policies under the ceiling; F1 ties favour lower compute. These three new policies are deterministic: no forced exits, randomized mixing, or filling unused budget.

Reporting uses the same previously inspected 2,000 development images per seed. These are exploratory development results, not independent confirmation. The official test files are blocked before I/O.

| Tuning ceiling | Method | Classification accuracy | Macro-F1 (SD) | Actual compute | Mean exit |
|---|---|---:|---:|---:|---:|
| 40% | margin | 90.83% | 0.9080 (0.0050) | 39.08% | 3.95 |
| 40% | penalty_ceiling | 90.68% | 0.9065 (0.0051) | 39.23% | 3.97 |
| 40% | confidence_ceiling | 90.72% | 0.9069 (0.0034) | 38.74% | 3.85 |
| 40% | previous_model_matched | 90.74% | 0.9071 (0.0056) | 39.82% | 4.03 |
| 40% | previous_confidence_matched | 90.81% | 0.9079 (0.0036) | 39.48% | 3.93 |
| 60% | margin | 90.97% | 0.9095 (0.0047) | 51.70% | 5.22 |
| 60% | penalty_ceiling | 90.83% | 0.9081 (0.0049) | 47.68% | 4.83 |
| 60% | confidence_ceiling | 90.97% | 0.9096 (0.0034) | 48.94% | 4.90 |
| 60% | previous_model_matched | 91.09% | 0.9107 (0.0040) | 59.98% | 6.07 |
| 60% | previous_confidence_matched | 91.10% | 0.9109 (0.0032) | 59.28% | 5.95 |
| 80% | margin | 91.03% | 0.9100 (0.0049) | 56.67% | 5.73 |
| 80% | penalty_ceiling | 90.98% | 0.9095 (0.0046) | 55.09% | 5.58 |
| 80% | confidence_ceiling | 90.97% | 0.9096 (0.0034) | 48.94% | 4.90 |
| 80% | previous_model_matched | 91.10% | 0.9109 (0.0027) | 80.03% | 8.04 |
| 80% | previous_confidence_matched | 91.08% | 0.9107 (0.0032) | 79.77% | 8.02 |

The two previous methods retain their old matched-budget policies as before/after controls. The fair new head-to-head comparison is margin versus confidence_ceiling; penalty_ceiling isolates the effect of changing budget handling without changing the exit rule. A reporting mean can drift above its tuning ceiling; no hard per-input or unseen-batch cap is claimed.

## Exact exit choices and chosen settings

| Ceiling | New margin: earliest correct available exit | Old matched model: same diagnostic |
|---|---:|---:|
| 40% | 47.84% | 45.91% |
| 60% | 32.82% | 20.94% |
| 80% | 27.09% | 10.52% |

At the 60% ceiling, the margin rule uses 51.70% compute versus the old model's 59.98%, with macro-F1 0.9095 versus 0.9107. The new confidence-ceiling baseline reaches 0.9096 F1 at 48.94% compute. The earlier bias lowers our compute and raises exact-exit matching, but does not establish superiority over confidence stopping.

This exact-match diagnostic excludes images with no correct candidate. It is stricter than classification correctness, and always choosing the cheapest exit can score highly on it while losing classification accuracy. Both kinds of performance and paired errors are retained in the JSON.

| Seed | Ceiling | Epsilon | Penalty control | Confidence threshold |
|---|---|---:|---:|---:|
| 0 | 40% | 0.0199526 | 0.0688552 | 0.82 |
| 0 | 60% | 0.00891251 | 0.0140484 | 0.968377223 |
| 0 | 80% | 0.00891251 | 0.0140484 | 0.968377223 |
| 1 | 40% | 0.0251189 | 0.0821558 | 0.84 |
| 1 | 60% | 0.00562341 | 0.02 | 0.93 |
| 1 | 80% | 0.000794328 | 0.00201334 | 0.93 |
| 2 | 40% | 0.0251189 | 0.0980255 | 0.83 |
| 2 | 60% | 0.00354813 | 0.00827037 | 0.968377223 |
| 2 | 80% | 0.00354813 | 0.00827037 | 0.968377223 |
| 3 | 40% | 0.0223872 | 0.0980255 | 0.83 |
| 3 | 60% | 0.00316228 | 0.0980255 | 0.92 |
| 3 | 80% | 0.00316228 | 0.0980255 | 0.92 |
| 4 | 40% | 0.0177828 | 0.0483654 | 0.82 |
| 4 | 60% | 0.00707946 | 0.0483654 | 0.82 |
| 4 | 80% | 0.000446684 | 0.000142365 | 0.82 |

## CPU timing at the 60% ceiling

One image at a time, 32 images and three repeats per seed, one CPU thread. Method order rotates across repeats. These are measurements of the current implementation, not hardware-independent predictions.

| Method | Mean milliseconds/image |
|---|---:|
| margin | 4.231 |
| penalty_ceiling | 4.144 |
| confidence_ceiling | 0.998 |

Actual choices and classes matched cached outputs in 90,000 image executions. Official test access attempts during reporting: 0.

## Reproduce and use

Run from the repository root; use a fresh output directory to keep prior reports immutable.

```sh
python margin_exit_study.py tune --out-dir results/early_exit_margin_reproduction
python margin_exit_study.py report --out-dir results/early_exit_margin_reproduction
```

The saved margin selection files work with the existing prediction command and frozen model:

```sh
python boosted_exit_router.py predict --model experiments/boosted_exit_router/seed0/deeper_100.json --selection experiments/early_exit_margin/seed0/margin_selection.json --backbone experiments/router_study/seed0/backbone.pt --images images.npy --budget 0.6
```

The policy JSON has equal lower/upper settings and zero mixture weight for compatibility with the old inference API; only one deterministic setting executes. A model hash binds each new policy to its predictor. Weights and old policies are unchanged. The selection manifest freezes tuning records before reporting.
