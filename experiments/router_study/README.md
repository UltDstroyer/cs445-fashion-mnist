# Learned exit-selector ablations

This study tests four proposed improvements separately and together, using five
fresh CNN seeds and the same disjoint data partitions for every comparison.
Results are exploratory; the official Fashion-MNIST test partition is never
opened by the study scripts.

## Fixed protocol

From the 60,000 official training images, stratified with split seed 20261209:

| Role | Images | Use |
|---|---:|---|
| Backbone training | 48,000 | CNN gradient updates |
| Selector fitting | 8,000 | Selector gradient updates; baseline uses a balanced 3,000-image subset |
| Tuning | 2,000 | CNN epoch selection and selector budget-policy selection |
| Reporting | 2,000 | Frozen comparisons, with no gradients or policy tuning |

Exact original image IDs and a hash of the training IDX files are recorded in
`protocol.json`. These partitions are disjoint within this experiment. Earlier
experiments informed the design, so a fresh split of the same training corpus
does not establish a final independent benchmark result.

The CNN architecture and optimizer match the original experiment: 10 exits,
71,668 parameters, mean exit cross-entropy, AdamW at 0.001, weight decay 0.0001,
30 epochs, batch size 128. Epoch selection uses mean macro-F1 across all exits on
the tuning images, breaking ties with lower loss. The checkpoints are trained
from scratch; the original frozen checkpoints are not changed.

| Variant | Objective | Inputs available by exit 2 | Candidate exits | Fitting images |
|---|---|---|---|---:|
| Baseline | Per-exit correctness BCE | Exit-2 pooled features and probabilities | 2–10 | 3,000 |
| Objective | Budget-conditioned, cost-derived choice targets | Same | 2–10 | 3,000 |
| History | Correctness BCE | Baseline plus exit-1/2 logits, prediction changes, feature changes and uncertainty summaries | 2–10 | 3,000 |
| Fewer exits | Correctness BCE | Baseline | 2, 4, 6, 10 | 3,000 |
| More data | Correctness BCE | Baseline | 2–10 | 8,000 |
| Combined | Cost-derived choice targets | History | 2, 4, 6, 10 | 8,000 |

All selectors use a 64-unit hidden layer, dropout 0.1, AdamW at 0.001, weight
decay 0.01, batch size 128 and 50 epochs. Normalization fits only selector-training
images. The history variant has 568 inputs; the baseline has 266. History pays
for exit 1's head as well as exit 2's head.

For the choice objective, every candidate's observed training cost is
`classification error + lambda * compute`. Softmax of negative regret gives the
choice targets; their temperature decreases from 0.1 to 0.01. Cross-entropy fits
these targets, and the compute penalty is an input to the selector. This avoids
the saturation found in a synthetic check of bare expected-regret training.
Training penalties are log-uniform over 0.001–4, with 5% zero. Future exit outputs
are supervision only; they are never selector inputs. Exact settings are frozen
in `router_settings.json` before fitting starts.

## Matching computation

The reporting budgets are 40%, 60% (primary) and 80% of the full CNN's
4,346,080 multiply-adds. Each selector's compute includes its MLP, the prefix,
probe heads and selected head, counting each once. Normalization, pooling,
activations and control flow are excluded under the original counting convention.

On the tuning partition, real policies are ordered by average compute. The two
neighbours bracketing each budget are selected and a mixture weight matches the
budget in expectation. Every image draws one of the two policies before its
selector runs, using deterministic, label-independent paired randomization.
The selector executes once; earlier CNN blocks are reused and unneeded heads are
skipped. Fixed shallow/deep endpoints execute the selector before overriding its
choice, so the charged selector cost is still real.

**Macro-F1 is measured from realized predictions, never interpolated.** Realized
compute can drift between tuning and reporting, and both values are reported.
Confidence and fixed-exit baselines use the same tuning/reporting images and
paired randomization, with their appropriate head costs.

The frozen success criterion at 60% compute is a mean paired macro-F1 gain over
confidence of at least 0.001 and larger than its across-seed SD, while mean
achieved compute is at most confidence plus 0.01. This is a descriptive
exploratory criterion, not a significance test. Secondary budgets and multiple
variants do not turn it into confirmatory evidence.

All model weights and selected policies are hashed in `selection_manifest.json`
before the reporting command can run. Reporting refuses changed files or an
existing report. The executable router is checked against cached choices and
classes on 128 reporting images per seed, variant and budget.

## Reproduce

Install `requirements.txt` and prepare the publisher's training IDX files using
`data.py` if needed. Run from the repository root with a new output directory:

```sh
python router_study_data.py --out-dir results/router_study_reproduction
python router_study.py fit --root results/router_study_reproduction --cache-dir results/router_study_reproduction/cache
python router_study.py report --root results/router_study_reproduction --cache-dir results/router_study_reproduction/cache
```

Backbone training saves progress after every epoch and resumes from it. Model
fitting saves each completed selector. Intermediate feature caches and resume
files are regenerated locally; final backbone and selector checkpoints are
included with the study. `neural_report.json` contains exact per-seed metrics,
summaries, execution checks and the decision about the conditional fallback.

If no neural change passes the primary criterion, `boosted_exit_router.py`
implements the requested fresh start with progressively more residual-boosted
trees. Its constant reference and 20/50/100-tree stages are reported separately.
