# One-shot exit prediction: first experiment

A learned selector can choose an exit once and execute that choice in a single
CNN pass. This first selector does **not improve the validation tradeoff over
confidence-based stopping on average**. The five trained selectors, per-seed
reports and summary are included here.

## What the selector learns

The backbone runs to exit 2. Its 16-channel feature map is pooled to 4×4 and
concatenated with exit 2's ten class probabilities: 266 inputs. A 266→64→9 MLP
predicts whether each candidate exit, 2–10, will classify the image correctly.
This has 17,673 parameters and costs 17,600 multiply-adds per image, about 0.405%
of the full CNN's cost.

The selector chooses the exit minimizing

`1 - predicted correctness + penalty * compute fraction`.

At inference, it sees no ground-truth label and no later exit's output. The
backbone reuses the computed prefix, runs the remaining blocks once, and evaluates
only the chosen classifier head. Images leave the active batch as they reach
their chosen exit. The existing EEFP corrector instead checks a learned stopping
score repeatedly at successive exits; this experiment makes one depth decision.

Training requires one full pass of each frozen CNN over the 6,000 validation
images to produce supervision. The CNN's parameters are never updated. Targets
are actual correctness at every candidate, allowing later exits to become wrong.
The learned probabilities are estimates, with no guarantee of choosing the
cheapest correct exit.

## Protocol

- Frozen backbone seeds: 0–4, from `frozen/checkpoints/`.
- The same class-balanced partition for every seed: 3,000 selector-training,
  1,500 policy-tuning, 1,500 reporting images. Image IDs are in every report.
- Feature normalization fits the selector-training images only.
- Fixed schedule: 50 epochs, AdamW, learning rate 0.001, weight decay 0.01,
  dropout 0.1, batch size 128. No reporting scores select epochs or weights.
- Penalty selection: zero plus 181 logarithmically spaced values from 0.0001
  to 100. Confidence uses the existing threshold grid plus a never-stop setting;
  fixed exits use exits 1–10. Each policy maximizes tuning macro-F1 under its
  budget, breaking ties with accuracy and then lower compute.
- All comparisons use the same tuning and reporting images. Reporting labels
  never select a penalty, threshold or fixed exit.
- These are validation results: the original backbone checkpoint selection
  already used this validation partition. No official test images were scored.
- Run on CPU with two threads, PyTorch 2.15.0+cpu. Per-run runtime versions and
  backbone hashes are recorded in the artifacts.

## Results

Mean across five seeds on the 1,500 reporting images per seed. Macro-F1 is measured
from actual selected predictions, not interpolated. Compute is the measured
multiply-add fraction of the full 4,346,080-MAC CNN; it includes the selector and
the probe head. Normalization, pooling, activations and scheduling are excluded,
consistent with the existing accounting.

| Tuning budget cap | Selector macro-F1 | Selector compute | Confidence macro-F1 | Confidence compute | Fixed-exit macro-F1 | Fixed-exit compute |
|---|---:|---:|---:|---:|---:|---:|
| 40% | 0.8981 | 39.87% | 0.9018 | 38.49% | 0.8885 | 37.60% |
| 60% | 0.9058 | 56.00% | 0.9081 | 51.85% | 0.9087 | 58.38% |
| 80% | 0.9058 | 57.73% | 0.9088 | 58.79% | 0.9083 | 72.93% |

The selector's paired macro-F1 differences from confidence are −0.00376,
−0.00229 and −0.00298 at the three caps, respectively. The corresponding
across-seed SDs of those differences are 0.00657, 0.00188 and 0.00184. These are
descriptive statistics, not significance tests.

Policies need not spend the full cap. Their settings are fixed using the tuning
partition, so reporting compute can also exceed a cap slightly. Consequently,
these are comparisons under a shared tuning budget constraint, not exactly
matched reporting compute. Scores cannot be compared directly with the earlier
6,000-image or half-B results, which used different reporting images and budget
interpolation.

For every seed and budget, actual routed inference on all 1,500 reporting images
reproduced the cached exit choices and predicted classes exactly. This checks
execution correctness, not real-time speed. Latency has not been measured.

There remains room between the learned selector and the label-aware reference
stored in the reports. That reference chooses the cheapest correct candidate,
or the cheapest candidate when all are wrong; it is an accuracy oracle requiring
labels, not an inference policy or a macro-F1 optimum.

Possible next experiments include richer prefix features or a different learning
objective. Neither is established as a cause of the current gap. Any adaptation
after inspecting these results should treat this reporting partition as
development data and reserve new untouched data for confirmatory evaluation.

## Reproduce and use

Run from the repository root after installing `requirements.txt`:

```sh
python router.py train --checkpoints frozen/checkpoints/cnn_final_seed0.pt frozen/checkpoints/cnn_final_seed1.pt frozen/checkpoints/cnn_final_seed2.pt frozen/checkpoints/cnn_final_seed3.pt frozen/checkpoints/cnn_final_seed4.pt --device cpu --threads 2 --out-dir results/exit_router_reproduction
```

The included `seedN/router.pt` files are ready to use. For new float images in
`[N,1,28,28]` format, scaled to `[0,1]`:

```sh
python router.py predict --router experiments/exit_router/seed0/router.pt --images images.npy --budget 0.6
```

The checkpoint binds to its backbone by SHA-256. Relocated backbones can be
supplied with `--backbone`. Training and prediction refuse existing output files.

`summary.json` contains the combined numbers above; `seedN/report.json` contains
partitions, training loss, complete tuning curves, selected settings, reporting
metrics, exit histograms, oracle reference and execution checks. The experiment
does not update the original frozen settings or final-test code.

Validation: 130 tests pass, including routing execution, compute accounting,
independence from future outputs and reporting labels, conditional learning,
checkpoint round trips and the existing project tests.
