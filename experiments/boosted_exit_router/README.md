# Restart: staged residual-boosted exit selection

The five neural changes did not pass the predefined success criterion at 60%
compute. This fallback therefore starts from a constant error predictor and adds
small regression trees in stages. The frozen CNN remains the clothing classifier.

## What is boosted

The input is only exit 2's ten class probabilities. Outputs are estimated error
rates at exits 2, 4, 6 and 10. The initial prediction is each candidate's mean
training error. Each new tree fits the residual between observed errors and the
ensemble's current predictions, then adds its prediction with learning rate 0.1.
All trees predict the four outputs together. This is multi-output gradient
boosting for squared error; it does not retrain or ensemble multiple CNNs.

The selector minimizes `predicted error + penalty * compute`. It runs once,
reuses the CNN prefix and continues to the selected exit. Later exits and labels
are never predictor inputs. The numerical softmax is float32 in both fitting and
executable inference.

| Stage | Trees | Maximum depth | Inputs | Selector-training images |
|---|---:|---:|---|---:|
| Constant reference | 0 | 0 | None | 8,000 |
| Stumps | 20 | 1 | Exit-2 probabilities | 8,000 |
| Shallow | 50 | 2 | Exit-2 probabilities | 8,000 |
| Deeper | 100 | 3 | Exit-2 probabilities | 8,000 |

Each tree requires at least 32 training images per leaf. Stages were specified
before their reporting scores were measured. They share the neural study's
48,000/8,000/2,000/2,000 partition, five frozen backbones, tuning policy grid,
budget mixtures and paired randomization. All stage weights and tuning choices
were hashed before reporting. This is a conditional exploratory follow-up using
the same reporting partition, not an independent confirmation. The official test
partition was not opened.

## Results at the primary 60% compute target

| Stage | Macro-F1 | Actual MAC fraction |
|---|---:|---:|
| Constant reference | 0.9102 | 60.09% |
| 20 stumps | 0.9099 | 60.01% |
| 50 shallow trees | 0.9105 | 59.70% |
| 100 deeper trees | 0.9107 | 59.98% |
| Confidence stopping | 0.9109 | 59.28% |

The 100-tree selector reduces the gap substantially compared with the neural
baseline (0.9062) and the neural more-data variant (0.9087). Its mean paired
difference from confidence is −0.00025 macro-F1 with across-seed SD 0.00125.
It does not establish a win over confidence. At 80% compute its +0.00010 mean
gain is also much smaller than its SD (0.00157).

Tree comparisons are not MACs. The implemented residual updates add four MACs
per tree per image; these are charged along with the CNN and probe heads.
Actual branch comparison counts are recorded separately. The 100-tree model
uses at most 300 tree comparisons per image. Normalization, activations,
softmax, routing control and memory traffic are excluded under the original MAC
convention, so these fractions alone do not establish execution speed.

On the current single-image CPU implementation, the 100-tree selector averaged
**4.29 ms/image**, compared with **1.04 ms/image** for its paired confidence
baseline: about **4.1× slower**. These are small implementation timings (32
images, three repeats, five seeds, one CPU thread), not a hardware-independent
benchmark. The constant reference was faster but does not adapt its exit to
the image. The progressively larger ensembles improved accuracy after the stump
stage while adding substantial Python/NumPy tree traversal overhead.

Full results, SDs, measured compute, timing tables and a figure are in
[RESULTS.md](RESULTS.md). Machine-readable data is in `boosted_report.json` and
`comparison.csv`. In 60 seed/stage/budget execution checks, 7,680 image executions
matched the cached exit choices and classes. Exported trees also reproduce the
training library's predictions exactly in tests.

## Reproduce and predict

Install the additional training dependency:

```sh
python -m pip install -r requirements-boosting.txt
```

After reproducing the neural study (and its failure decision), use a new output
directory for the staged fallback:

```sh
python boosted_exit_router.py fit --out-dir results/boosted_router_reproduction
python boosted_exit_router.py report --out-dir results/boosted_router_reproduction
```

Models are JSON with public tree arrays, rather than serialized sklearn objects.
Only training requires sklearn; tree inference uses NumPy. The trained models,
their tuning policies and backbone hashes are included for seeds 0–4. To predict
new unlabeled float32 images in `[N,1,28,28]` format, scaled to `[0,1]`:

```sh
python boosted_exit_router.py predict --model experiments/boosted_exit_router/seed0/deeper_100.json --selection experiments/boosted_exit_router/seed0/deeper_100_selection.json --backbone experiments/router_study/seed0/backbone.pt --images images.npy --budget 0.6
```

The result includes the predicted clothing class, chosen exit and tree comparison
count per image. The backbone hash must match. Existing reports and prediction
files are not overwritten. Regenerate tables and plots from saved JSON with
`python build_router_study_report.py`.
