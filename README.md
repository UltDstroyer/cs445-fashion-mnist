# CS 445: Early-Exit Rules on Fashion-MNIST

This project compares early-exit stopping rules on a small multi-exit network
that classifies clothing images. Easy images can stop at an early exit and save
computation; the question is which stopping rule gives the best tradeoff between
macro-F1 and computation.

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) contains 60,000
training images and 10,000 test images. Each image is 28 by 28 pixels in grayscale,
with one of ten clothing labels.

The network is a small multi-exit CNN:

    28 x 28 image -> 3x3 conv, stride 2 (16 channels, 14 x 14)
                  -> blocks 1-3: residual 3x3 conv, 16 channels at 14 x 14
                  -> block 4: residual 3x3 conv, stride 2, 32 channels at 7 x 7
                  -> blocks 5-10: residual 3x3 conv, 32 channels at 7 x 7

Each block is shortcut(h) + Conv(ReLU(GroupNorm(h))) and is followed by its own
head (GroupNorm, ReLU, average over the image, linear layer to 10 classes). Exit k
is the head after block k, and no blocks or heads share weights (71,668
parameters). A full pass costs 4,346,080 multiply-adds; stopping at exit k costs
11.0, 21.4, 31.8, 37.6, 48.0, 58.4, 68.8, 79.2, 89.6 or 100% of that. Training
uses the cross-entropy averaged over all ten exits, with AdamW at learning rate
0.001.

The first design was a multi-exit MLP (784->32 projection, ten 32->128->32
residual blocks). Its validation macro-F1 was flat across exits (exit 10 did not
beat exit 2), leaving the stopping rules nothing to trade off, so the project
switched to the CNN. The MLP is still available with --architecture mlp and is
preserved at the git tag mlp-multi-exit.

## Setup

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

On macOS/Linux, use .venv/bin/python in place of .venv\Scripts\python.exe.

## Prepare data and train

    .venv\Scripts\python.exe data.py
    .venv\Scripts\python.exe train.py --seed 0

Training runs for 30 epochs. There are two ways to run it:

**Fast, on a GPU.** The default, --device auto, uses an NVIDIA GPU (cuda) or an
Apple-silicon Mac's GPU (mps) when one is available, and otherwise the CPU.

    .venv/bin/python train.py --seed 0

**On a slower computer, on the CPU.** Use a few threads; for this small network
2 threads were faster than 6 on our test machine and leave the computer usable.
Progress is saved after every epoch, so a run can be stopped with Ctrl+C (or by
closing the laptop) and continued later with the same command plus --resume:

    .venv\Scripts\python.exe train.py --seed 0 --device cpu --threads 2
    .venv\Scripts\python.exe train.py --seed 0 --device cpu --threads 2 --resume

A resumed run continues exactly where it stopped, and --resume refuses to continue
if the model, data or training settings differ (only --epochs, --device and
--threads may change). Free Google Colab GPUs (cuda) are another option.

| Computer (one epoch, about 54,000 images) | Time per epoch | 30 epochs |
|---|--:|--:|
| Apple M5 Max GPU (mps) | 3.7 s | about 2 min |
| Apple M5 Max CPU, 2 threads | 27 s | about 13 min |
| Apple M5 Max CPU, 6 threads | 36 s | about 18 min |

Older laptops will be slower on the CPU. train.py prints each epoch's time and
an estimate for five seeds.

The same seed gives slightly different numbers on a GPU and on a CPU, so train
all five seeds used for the final results on one computer and device.
Checkpoints record the device used.

The first run downloads Fashion-MNIST from the publisher's HTTPS repository into
data/vision/. The official training partition is split into 54,000 training and
6,000 validation images. The split is stratified, so validation has 600 images
of each class, and it uses a fixed split seed (7) that stays the same across
training seeds. The official 10,000 test images remain separate. Pixels are
scaled to [0, 1] with no further normalization.

data.py prints class counts for each split and saves a summary to
results/data_summary.json: class counts, pixel statistics for the training and
validation images, a disjointness check and a fingerprint of the validation
images. Test images are counted only.

After each epoch, train.py scores every exit on the validation images (loss,
accuracy and macro-F1). The checkpoint keeps the epoch with the best macro-F1
averaged across exits, breaking ties with lower validation loss, so early exits
count as much as the last one. Test images are not used in training or
selection. The run reports its training time and an estimate for five seeds.

Default outputs:

- results/data_summary.json: split summary from data.py.
- checkpoints/multi_exit.pt: best validation checkpoint, with the architecture,
  split settings and per-exit validation scores.
- checkpoints/multi_exit_training.json: epoch-by-epoch validation scores for
  every exit, epoch times and training settings.
- checkpoints/multi_exit_resume.pt: progress saved after every epoch, used by
  --resume.
- results/multi_exit_val_outputs.npz and .json: every exit's validation outputs
  and scores, from evaluate.py.

Useful options:

    .venv\Scripts\python.exe train.py --seed 1 --epochs 20 --patience 4

--seed changes model initialization and training randomness. --split-seed changes
which official training images are reserved for validation; keep it fixed across
seeds. --architecture chooses cnn (default) or mlp; --channels and --downsample-at
change the CNN, and --width and --block-hidden change the MLP. --data-dir
changes the download/cache directory, and --no-download requires the data to
exist locally.

## Save per-exit outputs

    .venv\Scripts\python.exe evaluate.py --checkpoint checkpoints/multi_exit.pt

evaluate.py runs a trained network once over the validation images and saves
every exit's logits, the labels and the image indices to
results/multi_exit_val_outputs.npz, with per-exit accuracy, macro-F1 and loss in
results/multi_exit_val_outputs.json. Threshold sweeps and stopping rules work
from the .npz file with exit_outputs.load_exit_outputs, which needs only numpy:
no PyTorch, model or images. An existing validation output is replaced only
with --overwrite.

Each output file also records the network's compute: multiply-adds per image for
the stem, each block and each head (model.count_multiply_adds counts every
convolution and linear-layer weight used; normalization, activations, pooling
and biases are not counted). outputs.compute_profile() turns exit numbers into
compute as a share of the full model:

    profile = outputs.compute_profile()
    profile.fractions()               # cost of stopping at each exit
    profile.mean_fraction(exits)      # average cost for a stopping rule's exits

Stopping at exit k costs the stem, blocks 1 to k and every head from 1 to k,
because a stopping rule checks each of those heads. A fixed exit used on its own
needs only its own head: pass all_heads=False. The full model (never stopping
early) is 1.0.

The official test images are for the single final evaluation. evaluate.py
refuses --split test unless --confirm-final-test is also given, and never
overwrites an existing test output.

## The five final seeds

The results use seeds 0-4, all trained for 30 epochs with the same split on one
Apple-silicon Mac GPU (mps), each followed by its validation outputs (macOS/zsh):

    for s in 0 1 2 3 4; do
      .venv/bin/python train.py --seed $s --epochs 30 --patience 0 --split-seed 7 --device mps --out checkpoints/cnn_final_seed$s.pt
      .venv/bin/python evaluate.py --checkpoint checkpoints/cnn_final_seed$s.pt --split val --device mps
    done

Each seed takes about 1.1 minutes on an M5 Max. Training seed 0 twice gave
identical logits, so on this setup the runs repeat exactly.

## Baselines and the confidence sweep

    .venv\Scripts\python.exe logistic.py
    .venv\Scripts\python.exe sweep.py results/multi_exit_val_outputs.npz --logistic results/logistic_val_outputs.npz

logistic.py fits the sanity baseline, multinomial logistic regression on the 784
pixels (full-batch L-BFGS from zeros with a fixed L2 penalty of 1e-4, no tuning),
on the training images and saves its validation outputs.

sweep.py works from saved validation outputs only and reports:

- every fixed exit used on its own (compute charges only that exit's head);
- never stopping early, which must reproduce the last exit exactly;
- confidence-only stopping (Kaya et al.): from exit 2 onward, stop once the top
  class probability reaches a threshold, for thresholds from 0.10 to 1 - 1e-7
  (the exits are often overconfident, so many useful thresholds are above 0.99);
- the logistic-regression baseline, when given;
- a random sample of validation images with every exit's prediction, to inspect.

Results go to results/<name>_val_baselines.json. sweep.py refuses test-split
outputs unless --final-test is given. Stopping rules live in rules.py (numpy
only); applying a rule to saved outputs picks the same exits as running the
network one exit at a time.

rules.py also has the rules being compared with confidence only. Each may stop
from exit 2 onward and uses exit 10 if it never triggers:

- patience (Zhou et al.): stop once the predicted class has been unchanged for p
  transitions, so p + 1 exits in a row agree;
- confidence + agreement: top probability at least q, and the class equals the
  previous exit's;
- confidence + stability: top probability at least q, and no class probability
  moved more than delta since the previous exit (delta = 1 is confidence only);
- BEEM (Bajpai & Hanawal): a score that adds each exit's weight times its top
  probability while the class stays the same and restarts when it changes; stop
  once it reaches alpha. The weights are each exit's validation accuracy.

## Confidence correctors and the EEFP score

    .venv/bin/python corrector.py results/cnn_final_seed0_val_outputs.npz results/cnn_final_seed1_val_outputs.npz results/cnn_final_seed2_val_outputs.npz results/cnn_final_seed3_val_outputs.npz results/cnn_final_seed4_val_outputs.npz

Following Kubaty et al. (2026), exit m is a good place to stop for an image if
exit m is right or no later exit is right. The EEFP score of an exit is the
AUROC of a confidence score against that target. corrector.py splits the
validation images into two class-balanced halves (fixed seed 11), trains a
small MLP per exit 2-9 on half A to predict the target from the top-5 class
probabilities of every exit so far, and reports EEFP on half B for plain
confidence and for the corrector. It writes
results/correctors/<name>_correctors.npz and <name>_eefp.json. Each corrector
costs 640m + 128 multiply-adds at exit m, which the corrector rule is charged.

## Tuning the rules on validation

    .venv/bin/python tune.py results/cnn_final_seed0_val_outputs.npz results/cnn_final_seed1_val_outputs.npz results/cnn_final_seed2_val_outputs.npz results/cnn_final_seed3_val_outputs.npz results/cnn_final_seed4_val_outputs.npz --correctors results/correctors
    .venv/bin/python plots.py rules results/tuning_val.json

tune.py runs every rule at every setting on each seed's validation outputs:
fixed exits 1-10, patience 1-9, and for the confidence rules a shared grid of
thresholds (0.10-0.95 in steps of 0.01, then up to 1 - 1e-7), crossed with 11
values of delta for confidence + stability, BEEM's alpha from 0.02 to 10, and the
corrector's threshold on the same grid as confidence. The corrector rule is tuned
only on half B, and its validation comparison is against confidence only on half B. At each budget (40%, 60%, 80% of
the full network) a rule is represented by the two neighbouring settings that
bracket the budget and the weight that mixes them to exactly that compute;
confidence + stability keeps the delta whose curve scores best there. The
settings, the full curves and a summary against confidence only go to
results/tuning_val.json, and plots.py rules draws them
(results/figures/tuning_val_rules.png, with a CSV of the plotted numbers).
tune.py refuses test-split outputs.

## Freeze and the one-time test evaluation

    .venv/bin/python freeze.py

copies the recorded settings (frozen/settings.json, with the definition of
"helps"), the trained correctors and the five checkpoints into frozen/, with a
SHA-256 manifest. It never overwrites an existing freeze. The test images are
then scored once (plan step 13):

    for s in 0 1 2 3 4; do
      .venv/bin/python evaluate.py --checkpoint frozen/checkpoints/cnn_final_seed$s.pt --split test --confirm-final-test
    done
    .venv/bin/python final.py results/cnn_final_seed0_test_outputs.npz results/cnn_final_seed1_test_outputs.npz results/cnn_final_seed2_test_outputs.npz results/cnn_final_seed3_test_outputs.npz results/cnn_final_seed4_test_outputs.npz --confirm-final-test

final.py checks every frozen file against the manifest, applies the frozen
settings without retuning, and writes results/final_test.json (never
overwritten): macro-F1, compute reached on test, the paired difference from
confidence only, whether each rule helps, and the validation-to-test gap.

## Figures

    .venv\Scripts\python.exe plots.py exits --series "CNN=results/multi_exit_val_outputs.npz" --logistic results/logistic_val_outputs.npz
    .venv\Scripts\python.exe plots.py confidence results/multi_exit_val_baselines.json

plots.py draws from saved validation outputs only and writes PNGs, each with a
CSV of the plotted numbers, to results/figures/:

- exits: validation macro-F1 and accuracy at every exit (up to two networks,
  given as NAME=outputs.npz), with the logistic-regression baseline as a
  reference line;
- confidence: macro-F1 against compute for the fixed exits and confidence-only
  stopping, from sweep.py's results, with the 40%, 60% and 80% budgets marked.

## Offline pipeline check

    .venv\Scripts\python.exe data.py --demo
    .venv\Scripts\python.exe train.py --demo --epochs 2 --out checkpoints/demo.pt
    .venv\Scripts\python.exe evaluate.py --checkpoint checkpoints/demo.pt
    .venv\Scripts\python.exe logistic.py --demo
    .venv\Scripts\python.exe sweep.py results/demo_val_outputs.npz --logistic results/logistic_demo_val_outputs.npz

Demo mode creates artificial ten-class images for checking the code. Its metrics
are not Fashion-MNIST benchmark results.

## Tests

    .venv\Scripts\python.exe -m pip install pytest
    .venv\Scripts\python.exe -m pytest -q

## Project files

- data.py: image loading, stratified train/validation split, [0, 1] scaling and split summary.
- model.py: the multi-exit CNN and MLP (sharing stop-anywhere sequential
  inference) and a helper that rebuilds either from a checkpoint.
- train.py: multi-exit training, per-exit validation scoring, checkpoint
  selection, timing, GPU/CPU choice and resuming.
- evaluate.py: runs a checkpoint over the validation (or, once, the test) images
  and saves every exit's outputs.
- exit_outputs.py: saving and loading those outputs, per-exit metrics and
  compute accounting, with numpy only.
- rules.py: stopping rules applied to saved outputs (numpy only).
- logistic.py: the logistic-regression baseline on pixels.
- corrector.py: EEFP stopping targets and score, and the confidence correctors.
- tune.py: tunes every rule on validation and records its settings at each budget.
- freeze.py and final.py: the freeze (step 12) and the one-time test evaluation (step 13).
- sweep.py: fixed exits, never-stop check, confidence sweep and a sample of
  predictions to inspect.
- plots.py: figures (with CSV tables) from saved validation outputs.
- tests/: offline tests for the data pipeline, model, training and evaluation.

## Earlier EEG experiment

This project began as a recurrent-network experiment on EEG data. That code was
removed from the working branch and is preserved at the git tag eeg-archive.
EEG checkpoints cannot be evaluated with the current commands.

## Experimental branch: predict an exit once

`router.py` trains a small auxiliary model to choose the classifier's exit in
advance. By default the CNN runs through exit 2, the router predicts the chance
that each candidate exit (2–10) will be correct, and it chooses the exit minimizing
`predicted error + penalty * compute`. The CNN then continues directly to that
exit, reusing the prefix and skipping unneeded classifier heads. The router is
called once per image; it never inspects future exits or labels during inference.
`--probe-exit 0` chooses from the stem alone, before any classifier head runs.

Training still needs examples of what later exits would do: one full pass of the
frozen backbone produces these supervision targets. Its weights remain fixed.
The router reads 4×4 spatially pooled prefix features plus the probe exit's class
probabilities (when a probe is used), through a 64-unit MLP. Binary cross-entropy
trains one correctness prediction per candidate exit, allowing deeper exits to
become worse as well as better. This is a predictor, not knowledge of the ideal
exit: its choices can be wrong.

```sh
python router.py train --checkpoints frozen/checkpoints/cnn_final_seed0.pt frozen/checkpoints/cnn_final_seed1.pt frozen/checkpoints/cnn_final_seed2.pt frozen/checkpoints/cnn_final_seed3.pt frozen/checkpoints/cnn_final_seed4.pt --device cpu --threads 2 --out-dir results/exit_router_reproduction
```

The original 6,000 validation images are split, stratified with fixed seeds, into
3,000 router-fitting, 1,500 policy-tuning and 1,500 reporting images. The router
uses a fixed 50-epoch schedule. For each compute budget, its penalty and the
confidence and fixed-exit baselines are selected using only the tuning images,
then applied unchanged to the reporting images. All use the same partitions.
These are **validation-only exploratory results**: the backbone's epoch was
selected on the original validation set. The official test evaluation and the
existing frozen experiment remain separate.

Compute includes the prefix, router, probe head and selected head, counting each
once. It uses the same multiply-add convention as the existing experiment;
pooling, activations, normalization and scheduling overhead are excluded.
Policies are real settings under the tuning budget: no interpolation of macro-F1.
They can use less compute than the budget, and report compute can drift, so read
the measured compute beside every score. Multiply-add savings do not establish a
latency improvement.

Each run saves `<out-dir>/seedN/router.pt` and `report.json`, with
the backbone hash, partition image IDs, selected policies, training loss, exact
metrics, exit histograms and a check that actual routed inference reproduces the
cached exits and predictions. `summary.json` combines the seeds. Existing runs
are not overwritten; use `--out-dir` for another experiment. The first five-seed
run and trained selectors are included in `experiments/exit_router/`; see its
[report](experiments/exit_router/README.md) for results and limitations. This first
selector trails confidence-based stopping on average.

To route new images, save float32 images shaped `[N,1,28,28]`, scaled to `[0,1]`,
in `images.npy`:

```sh
python router.py predict --router experiments/exit_router/seed0/router.pt --images images.npy --budget 0.6
```

This writes predictions and the chosen exit for each image. No labels are needed.
If relocating the backbone checkpoint, pass `--backbone`; its hash must match.

### Controlled follow-up experiments

`router_study_data.py` and `router_study.py` test cost-aware exit-choice training,
prefix history, fewer candidate exits and more independent selector-training
data, separately and together. They train five fresh backbones with disjoint
CNN-fitting, selector-fitting, tuning and reporting partitions, and compare
actual predictions at matched expected compute. See the
[study protocol and results](experiments/router_study/README.md).

When the frozen neural success criterion fails, `boosted_exit_router.py` starts
a separate staged selector from a constant reference through shallow residual
boosting. Training that optional fallback requires `requirements-boosting.txt`;
exported JSON models use NumPy for tree inference. Tree comparisons and latency
are measured separately from multiply-add counts.

The [completed staged fallback](experiments/boosted_exit_router/README.md) trains
constant, 20-stump, 50-tree and 100-tree selectors. The 100-tree model nearly
matches confidence stopping's accuracy at 60% compute, but its current Python
tree inference is about four times slower on the measured CPU workload. The
models, selected policies, execution checks, plots and timing results are saved
with the experiment.

### Development-only stopping comparisons

`compare_early_exit.py` compares the trained boosted selector with the actual
confidence rule and scoring functions from `main`, on the same frozen CNNs and
development images. Their source hashes are pinned in
`main_baseline_reference.json`. It also checks never-stop and always-exit-2
controls, reports paired disagreements, and distinguishes clothing accuracy from
matching the earliest correct exit. No fitting or threshold tuning occurs.

```sh
python -m pytest -q
python compare_early_exit.py --out-dir results/early_exit_comparison
```

The comparison verifies cached choices against actual inference on every
development reporting image, at all three budgets and five seeds. A file-access
guard blocks official Fashion-MNIST test files in both the comparison and the
test suite. The new tests follow `main`'s minimum-exit, fallback, compute and
sequential-inference checks, adding future-output independence, exact-exit
diagnostics, paired errors and near-one confidence-threshold rounding cases.

The [saved comparison](experiments/early_exit_comparison/README.md) includes exact
metrics and provenance. Its reporting images were previously used in development;
these are regression comparisons, not new independent benchmark results.

### Earlier near-best exit with a compute ceiling

The boosted predictor also supports `{"margin": epsilon}`: choose the earliest
candidate whose predicted error is no more than epsilon above the best predicted
error. Epsilon zero picks the minimum predicted error, breaking ties earlier;
larger values can only move the decision earlier. CNN and tree weights are reused.

`margin_exit_study.py` selects epsilon on tuning images, then freezes it before
development reporting. It compares the new margin rule, the existing cost-penalty
rule and confidence stopping as **deterministic policies under compute ceilings**.
No mixture fills unused budget. The old matched-budget policies are retained as
before/after controls. Use a fresh directory to reproduce:

```sh
python margin_exit_study.py tune --out-dir results/early_exit_margin_reproduction
python margin_exit_study.py report --out-dir results/early_exit_margin_reproduction
```

See the [margin-rule results and prediction command](experiments/early_exit_margin/README.md).
The selected margin files work with the existing `boosted_exit_router.py predict`
command and are bound to the frozen predictor by SHA-256. The official test-file
guard remains active during tuning, reporting and the test suite.

## Limitations

Use multiple training seeds and hold out the test set when comparing model
settings. No trained accuracy is assumed from the architecture alone.

## AI use

AI assistance: ChatGPT wrote and checked the initial model, data pipeline, training,
evaluation, and tests. The research experiments and interpretation remain ongoing.

Claude (Anthropic) helped plan the early-exit experiments, removed the EEG code,
and wrote the stratified split, the multi-exit MLP and CNN, multi-exit training,
per-exit evaluation, compute accounting, the baselines and confidence sweep, the figures,
the patience, confidence + agreement, confidence + stability and BEEM rules, the EEFP
score and confidence correctors, the freeze and final-evaluation scripts, the tuning on
validation and the rule-comparison figure, and their tests.

ChatGPT added the experimental one-shot exit router, training and inference
commands, separate validation partitions, comparison reports, and router tests.
