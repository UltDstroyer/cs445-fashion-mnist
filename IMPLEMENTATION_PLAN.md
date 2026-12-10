# Implementation Plan: Early-Exit Rules on Fashion-MNIST

Alex Furlich and Lena Fauntleroy, CS 445. Drafted with AI assistance (Claude) on November 22, 2026.

**Source:** the project plan on pages 7–12 of [Bibliography_Fashion_MNIST_Updated.pdf](Bibliography_Fashion_MNIST_Updated.pdf).

**Research question:** Does adding an agreement or stability condition to confidence-threshold early exiting improve the tradeoff between accuracy and computation on Fashion-MNIST, as measured by macro-F1 on held-out test images?

**Status (December 9, 2026):** the checkpoint has been submitted. Work is on main of [the repo](cs445-adaptive-recurrence/) in the class repository (Alex-Experimental-start has been merged). Phase A is done except training the five final seeds. Steps 9–11 are done, including BEEM and the EEFP confidence corrector (December 7, 2026). The freeze (step 12) was made on December 7, 2026 (tag freeze). The one-time test evaluation (step 13) was run on December 9, 2026. Latency (step 14) was measured the same day. Next: analysis and write-up (step 15). The end product is a poster of results; process details are explained verbally at the session.

> **Test images are for one final evaluation only (step 13).** Score validation images during development.

## Contents

1. [Decisions to make before coding](#1-decisions-to-make-before-coding)
2. [Phase A: by the checkpoint](#2-phase-a-by-the-checkpoint)
3. [Phase B: by the poster draft](#3-phase-b-by-the-poster-draft)
4. [Phase C: before the poster session](#4-phase-c-before-the-poster-session)
5. [Results to collect](#5-results-to-collect)
6. [Division of work](#6-division-of-work)
7. [Fallbacks](#7-fallbacks)
8. [Corrections to the submitted document](#8-corrections-to-the-submitted-document)

---

## 1. Decisions to make before coding

Decisions 1.1–1.3 were adopted on November 22, 2026.

- [x] Network size agreed: 784→32 projection with ten 32→128→32 residual blocks (1.1). Superseded by the multi-exit 2D CNN after the step-8 gate.
- [x] Rule definitions agreed, including confidence + agreement (1.2)
- [x] Definition of "helps" agreed, with 60% as the primary budget (1.3)

### 1.1 Network size

Every image pays for the projection from 784 pixels, so a large projection puts the 40% and 60% compute targets out of reach.

| | Rejected design | **Adopted design** |
|---|--:|--:|
| Projection | 784→64 | 784→32 |
| Each of 10 blocks | 64→64 | 32→128→32, residual |
| Each of 10 heads | 64→10 | 32→10 |
| Parameters (before any normalization layers) | 98,340 | 111,940 |
| Multiply-adds, full model | 97,536 | 110,208 |
| **Cheapest allowed stop (exit 2)** | **61.2%** | **38.2%** |
| Targets reachable (40% / 60% / 80%) | no / no / yes | yes / yes / yes |

Multiply-adds count linear-layer weights, including every head evaluated up to the exit.

**Superseded on November 22, 2026.** The MLP above failed the step-8 gate on two seeds (see step 8), so the project switched to the plan's fallback, a small 2D CNN. The MLP is preserved at the tag mlp-multi-exit.

**Revised design: multi-exit 2D CNN**

| Part | Shape | Multiply-adds | Parameters |
|---|---|--:|--:|
| Stem | 3×3 conv, stride 2: 1→16 channels, 28×28→14×14 | 28,224 | 160 |
| Blocks 1–3 (each) | residual 3×3 conv, 16→16 at 14×14 | 451,584 | 2,352 |
| Block 4 | residual 3×3 conv, stride 2: 16→32, 14×14→7×7 (1×1 shortcut) | 250,880 | 5,216 |
| Blocks 5–10 (each) | residual 3×3 conv, 32→32 at 7×7 | 451,584 | 9,312 |
| Heads (each) | normalize, average over the image, linear to 10 classes | 160 or 320 | 202 or 394 |
| **Total** | | **4,346,080** | **71,668** |

Cumulative compute by exit: 11.0%, **21.4%** (exit 2), 31.8%, 37.6%, 48.0%, 58.4%, 68.8%, 79.2%, 89.6%, 100%. All three targets (40% / 60% / 80%) are reachable. Multiply-adds count convolution and linear weights; normalization, ReLU and pooling are not counted.

### 1.2 Rule definitions

Every adaptive rule may stop from exit 2 onward and uses exit 10 if it never triggers.

| Rule | Stops at exit k when | Setting to sweep |
|---|---|---|
| Fixed exit | k is the chosen exit | k = 1–10 |
| Confidence only | top probability ≥ q | q |
| Patience | class has been unchanged for p transitions (p+1 exits agree) | p = 1–9 |
| Confidence + agreement | top probability ≥ q, and class equals the previous exit's | q |
| Confidence + stability | top probability ≥ q, and no class probability moved more than δ since the previous exit | q, δ |
| BEEM (optional) | accumulated score S ≥ α | α |
| EEFP corrector (added December 7, 2026) | a trained corrector's stopping probability ≥ τ | τ |

- **Confidence + agreement is an adopted addition to the submitted plan.** The question asks about agreement *or* stability added to confidence, and the submitted rules don't test agreement that way. State this addition in the write-up. Kept on December 7, 2026, even though the checkpoint's next steps listed only patience and confidence + stability (likely an oversight there).
- **Confidence + stability contains confidence only** as the case δ = 1. After tuning it can't lose on validation, so only a gain that holds on test counts.
- **BEEM score:** add (exit weight × confidence) to S while the class is unchanged. When the class changes, reset S to the current exit's weighted confidence. Use each exit's validation accuracy as its weight.
- **Differences from Bajpai & Hanawal (checked against the paper, December 7, 2026):** the score matches their eq. 2 and the weights their BEEM-A variant. We use one α shared by all exits and sweep it to hit each budget (their "classical" option, section 3.4), not their per-exit thresholds from eq. 3, which aim to beat the final layer rather than to meet a compute budget. Exit 1 adds to S but cannot stop an image, as with every rule here. Their exits are also trained with a distillation (KL) term and a cost-weighted loss; ours use the mean cross-entropy over exits. The weights are each seed's validation accuracies, frozen with the settings so test uses them unchanged.
- **EEFP corrector (Kubaty et al., 2026), adopted addition:** the paper's "history" confidence corrector. For each exit 2–9, a 2-layer MLP (128 hidden units) reads the probabilities that exits 1..m give to exit m's top-5 classes and predicts the ideal stopping target (exit m is right, or no later exit is). Trained with binary cross-entropy on half A of validation (3,000 images, class-balanced, seed 11); its threshold is tuned on half B only, and its validation comparison is against confidence only tuned on half B. The correctors' own compute (640m + 128 multiply-adds at exit m) is charged, so never stopping costs 100.7%. Differences from the paper: one threshold for all exits, swept to our budgets, instead of their per-exit thresholds from Huang et al.; no corrector at exit 1 (it cannot stop) or exit 10 (always stops); 50 epochs, AdamW, learning rate 0.001 (the paper gives no training schedule). It is a learned rule, unlike the hand-written ones, so report it separately from the research question's agreement and stability rules.
- **Difference from Kaya et al.:** when no exit triggers, they output the most confident exit. We use exit 10 so that "never stop" reproduces the last exit. State this in the write-up.

### 1.3 Definition of "helps"

A rule helps if, at the same compute budget, its mean per-seed macro-F1 difference from confidence only is positive and larger than the standard deviation of those differences.

The primary budget is 60%. Results at 40% and 80% are secondary.

---

## 2. Phase A: by the checkpoint

### Step 1: Clean up the repo

- [x] Tag the current commit (tag eeg-archive on 5ede2af)
- [x] Remove or archive the EEG code, its tests and its requirements
- [x] Restore the AI-use statement in the README
- [x] Add the AI use behind Lena's commit 5ede2af (the Fashion-MNIST rewrite) to the README (the existing ChatGPT statement covers it; confirmed December 7, 2026)
- [x] Commit the cleanup (6fa96b1) and push the branch and tag to origin (Alex's fork)

*Done when:* tests pass and only Fashion-MNIST code is active. (Tests pass: 18 of 18, November 22, 2026.)

### Step 2: Fix the data pipeline ([data.py](cs445-adaptive-recurrence/data.py))

- [x] Replace the random 50,000/10,000 split with a stratified 54,000/6,000 split
- [x] Keep one split seed for all training seeds (split seed 7, separate from the training seed)
- [x] Scale pixels to [0, 1] only, as the plan says (evaluate.py now rejects checkpoints made with the old split or standardization)
- [x] Save summary statistics (python data.py writes results/data_summary.json)
- [x] Commit and push (3305751 on Alex-Experimental-start in the class repo)

*Done when:* splits are disjoint and validation has 600 images per class. (Met on the real data, November 22, 2026: 5,400 training and 600 validation images per class, no overlap; 19 of 19 tests pass.)

### Step 3: Build the multi-exit model ([model.py](cs445-adaptive-recurrence/model.py))

- [x] Projection, 10 distinct blocks and 10 classifier heads (MultiExitClassifier; each block adds a LayerNorm, so 112,580 parameters)
- [x] Forward pass that returns every exit's logits
- [x] Sequential inference that can stop partway through (predict_sequential)
- [x] Commit and push

*Done when:* output is [batch, 10 exits, 10 classes] and no blocks or heads share weights. (Met November 22, 2026; 32 of 32 tests pass. train.py switches to this model in step 4.) The MLP built here was later replaced by the multi-exit CNN (see step 4 and section 1.1), which meets the same criteria.

### Step 4: Adapt training ([train.py](cs445-adaptive-recurrence/train.py))

- [x] Average the cross-entropy loss over all exits
- [x] Keep the epoch with the best mean validation macro-F1 across exits (selecting on exit 10 alone would favor deep exits)
- [x] Record training time
- [x] Commit and push (6334a72, tagged mlp-multi-exit)
- [x] Redo for the CNN: add the CNN to model.py and let train.py choose it (CNN is the default; 52 of 52 tests pass)
- [x] Commit and push the CNN
- [x] Train for 30 epochs (decided by Alex, November 22, 2026)
- [x] Two ways to train: GPU (--device auto picks cuda or mps; about 2 minutes per seed on Alex's Mac) and CPU for slower computers (--device cpu --threads 2, with --resume after an interruption)
- [x] Train all five final seeds on one computer and device (GPU and CPU numbers differ slightly for the same seed). Decided December 7, 2026: Alex's Mac GPU (mps). Done in step 10.
- [x] Commit and push the training options

*Done when:* one seed trains and the time for five seeds can be estimated. (Met November 22, 2026 for the MLP. For the 30-epoch CNN: about 2 minutes per seed on Alex's Mac GPU, so about 10 minutes for five seeds.)

### Step 5: Save validation outputs

- [x] Separate validation evaluation from test evaluation, with validation as the default (evaluate.py; the test split needs --confirm-final-test and is never overwritten)
- [x] Save labels and every exit's logits (.npz plus a .json summary; exit_outputs.py loads them with numpy only)
- [x] Commit and push

*Done when:* threshold sweeps run from saved files without the model or test set. (Met November 22, 2026: a test loads saved outputs with PyTorch blocked; on the real CNN seed-0 checkpoint the saved validation outputs reproduce training's per-exit scores exactly; 62 of 62 tests pass. The unused single-exit DNN was removed and stays in git history.)

### Step 6: Add compute accounting

- [x] Count the stem plus every block and head executed, in code that the sweeps can use (model.count_multiply_adds; evaluate.py saves the counts in every output file)
- [x] Express compute as a fraction of the full model (ComputeProfile in exit_outputs.py, numpy only; adaptive rules pay for every head checked, fixed exits only for their own)
- [x] Commit and push

*Done when:* totals match the hand count in section 1.1. (Met November 22, 2026: the measured counts equal the hand count part by part for the CNN, 4,346,080 in total, and for the MLP, 110,208; 70 of 70 tests pass.)

### Step 7: Add baselines and the confidence rule

- [x] Logistic regression on the 784 pixels (logistic.py)
- [x] Each fixed exit (sweep.py)
- [x] Confidence sweep, including thresholds very near 1 (exits are often overconfident) (sweep.py; 0.10 to 1 − 1e−7)
- [x] Inspect a sample of actual predictions (sweep.py prints a random sample; see below)
- [x] Commit and push

*Done when:* a never-stop setting exactly reproduces exit 10. (Met November 22, 2026, on the 30-epoch CNN seed 0 and in the tests; 80 of 80 tests pass.)

**Results, 30-epoch CNN seed 0 (trained on the GPU, validation only):**

| | Compute | Macro-F1 |
|---|--:|--:|
| Logistic regression on pixels | 0.2% | 0.857 |
| Fixed exit 1 / 2 / 4 / 6 / 10 | 11% / 21% / 38% / 58% / 100% | 0.750 / 0.811 / 0.881 / 0.904 / 0.906 |
| Confidence only, q = 0.85 | 40% | 0.902 |
| Confidence only, q ≈ 0.968 | 57% | 0.907 |
| Confidence only, q = 0.999 | 83% | 0.906 |

- Confidence-only stopping already matches the full model at about half the compute, so it is a strong baseline. The other rules have little room above it on average; the question is whether they do better at the lowest budgets or on confusable classes.
- Exits are overconfident: reaching 80% or more compute needs thresholds above 0.999, which the sweep covers.
- Exits 1–2 score below the logistic-regression baseline. Early heads see only small patches of the image.
- The inspected sample shows overthinking: image #16424 (a dress) is right at exits 1–3 and then called a coat, and #54667 (an ankle boot) is right at exits 1–4 and then called a sneaker. The confidence rule at 0.9 ran both to exit 10 and got them wrong; a patience rule could have stopped earlier on the agreeing exits.

### Step 8: Decision gate

- [x] Plot validation accuracy and macro-F1 by exit, using a 30-epoch CNN (plots.py exits → results/figures/exits_val.png, with the 12-epoch MLP and the logistic baseline for comparison). On the 30-epoch seed 0, exit 2 scores 0.811 and exit 10 0.906, so the gap (+9.5 pts) still passes the gate.
- [x] Decide together whether to keep the model (keep the CNN; Alex November 22, Lena confirmed)
- [x] Commit and push

*Suggested criterion:* if exit 10 beats exit 2 by less than about 1 percentage point, try a second seed to confirm, then switch to a small 2D CNN before building further.

**MLP result (November 22, 2026, validation only):** failed the gate.

| Validation macro-F1 | Exit 1 | Exit 2 | Exit 10 | Exit 10 minus exit 2 |
|---|--:|--:|--:|--:|
| Seed 0 | 0.884 | 0.891 | 0.888 | −0.30 pts |
| Seed 2 | 0.887 | 0.888 | 0.887 | −0.06 pts |

Exits 2–10 agreed on 95–96% of images. Picking the best exit for every image would reach only 0.907, against 0.887–0.889 at exit 10.

- [x] Decision: switch to the 2D CNN in section 1.1 (Alex, November 22, 2026; Lena confirmed)
- [x] Rerun this gate on the CNN with two seeds before building steps 5 onward

**CNN result (November 22, 2026, validation only, 12 epochs):** passed the gate.

| Validation macro-F1 | Exit 1 | Exit 2 | Exit 4 | Exit 6 | Exit 10 | Exit 10 minus exit 2 |
|---|--:|--:|--:|--:|--:|--:|
| Seed 0 | 0.718 | 0.764 | 0.850 | 0.875 | 0.882 | +11.8 pts |
| Seed 2 | 0.722 | 0.766 | 0.857 | 0.878 | 0.879 | +11.3 pts |

Exits 2–10 agreed on 76% of images. Exit 2 was right where exit 10 was wrong on 2–4% of images. Picking the best exit for every image would reach 0.92–0.93. One seed takes about 7 minutes on a laptop CPU. Validation scores were still rising at epoch 12 (best epochs 12 and 11), so training was extended to 30 epochs (see step 4).

### Checkpoint deliverables

All outputs are gitignored and regenerated with the README commands.

- [x] Split summary (results/data_summary.json)
- [x] Per-exit plot (results/figures/exits_val.png)
- [x] Baseline table (results/cnn_e30_seed0_val_baselines.json; printed by sweep.py)
- [x] Validation confidence curve (results/figures/cnn_e30_seed0_val_baselines_confidence.png)
- [x] Passing sanity checks (never-stop reproduces exit 10; rules on saved outputs match sequential inference; 83 of 83 tests pass)

---

## 3. Phase B: by the poster draft

### Step 9: Implement the remaining rules

- [x] Patience (rules.patience_exits)
- [x] Confidence + agreement (rules.confidence_agreement_exits)
- [x] Confidence + stability (rules.confidence_stability_exits)
- [x] BEEM (rules.beem_exits; moved before the freeze on December 7, 2026, since a rule added after the test evaluation could only be reported as an afterthought)
- [x] EEFP confidence corrector and EEFP score (corrector.py; added December 7, 2026, before the freeze for the same reason)

*Done when:* each rule works on saved logits and passes tests on hand-written examples with known exit points. (Met December 7, 2026: hand-written tests give known exit points for each rule; stability with δ = 1 equals confidence only; each rule on saved logits matches sequential inference; 92 of 92 tests pass. BEEM added the same day: its test reproduces the worked example in the paper's Figure 1.)

**First look, 30-epoch CNN seed 0 (validation only, settings not yet matched by compute):**

| Rule | Compute | Macro-F1 |
|---|--:|--:|
| Patience p = 2 / 3 / 5 | 35% / 44% / 66% | 0.859 / 0.892 / 0.905 |
| Confidence only, q = 0.85 | 40% | 0.902 |
| Confidence + agreement, q = 0.85 | 40% | 0.902 |
| Confidence + stability, q = 0.85, δ = 0.05 | 49% | 0.904 |

- At the same q, agreement almost never changes the exit: when an exit is that confident, it nearly always agrees with the previous one. Any difference will show at low q (low budgets), which step 11 covers.
- Patience at p = 2 stops both overthinking examples from step 7 (#16424 and #54667) correctly at exit 3.

### Step 10: Train five seeds

- [x] Train seeds 0–4 for 30 epochs with identical settings, the same split, and on one computer and device (Alex's Mac GPU, checkpoints/cnn_final_seed0–4.pt)
- [x] Save a checkpoint, history and validation outputs for each (results/cnn_final_seed0–4_val_outputs.npz)

*Done when:* all five runs can be reproduced from documented commands. (Met December 7, 2026: the commands are in the README; retraining seed 0 reproduced the earlier seed-0 run's logits exactly. About 1.1 minutes per seed.)

**Validation macro-F1 by exit, five seeds:**

| Exit | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Compute (fixed exit) | 11% | 21% | 32% | 38% | 48% | 58% | 69% | 79% | 90% | 100% |
| Mean | 0.762 | 0.813 | 0.841 | 0.886 | 0.904 | 0.908 | 0.910 | 0.909 | 0.909 | 0.909 |
| SD | 0.014 | 0.004 | 0.008 | 0.004 | 0.003 | 0.003 | 0.004 | 0.004 | 0.005 | 0.005 |

- Accuracy levels off after exit 6 (58% of compute): exits 7–10 differ by at most 0.001 on average. At the 60% and 80% budgets every sensible rule should be near the ceiling, so differences between rules are most likely at 40%.
- Best epochs were 27–30, so validation scores were still creeping up at the end of training. Training stays at 30 epochs, as decided.

### Step 11: Tune on validation

- [x] For each seed and rule, sweep the settings and build the compute vs. macro-F1 curve (tune.py)
- [x] At each budget, record the best setting, or the two neighboring settings and the interpolation weight between them
- [x] Mark real (non-interpolated) points on plots, especially for patience, which has only nine (plots.py rules)

*Done when:* every seed, rule and budget has recorded settings, or is marked unreachable. (Met December 7, 2026: all 5 seeds × 5 rules × 3 budgets have recorded settings and none is unreachable; results/tuning_val.json; 103 of 103 tests pass.)

**How settings are recorded (decided December 7, 2026):**
- Neighbors are adjacent settings in the grid. Compute never decreases as the threshold, patience or exit rises, so the pair that brackets a budget is unique.
- Confidence + stability has one curve over the thresholds for each δ; the δ whose curve scores best at the budget is kept. Its δ = 1 curve is confidence only.
- The weight w mixes the two settings so average compute equals the budget. Compute and accuracy of the mix are exact; macro-F1 is the same weighted average (an approximation). Step 13 applies the same two settings and w to test (tune.apply_recorded), so test compute will drift slightly from the budget.
- A first version kept the best mix of *any* two settings (the upper envelope). It was dropped: at 80% it mixed q ≈ 0.975 (59% compute) with q ≈ 0.9999992 (near 100%), which matches neither the plan nor any single threshold.
- Grids: thresholds 0.10–0.95 by 0.01, then 1 − 10^−k for k = 1.4 to 7.0 by 0.1; δ ∈ {0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1}; patience 1–9; BEEM α 0.02–10 by 0.02.

**Validation results, five seeds (macro-F1 mean (SD); paired difference from confidence only, in macro-F1):**

| Rule | 40% | 60% (primary) | 80% |
|---|--:|--:|--:|
| Confidence only | 0.9049 (0.0050) | 0.9092 (0.0048) | 0.9092 (0.0049) |
| Confidence + agreement | −0.0003 (0.0002) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| Confidence + stability | +0.0000 (0.0000) | +0.0002 (0.0002) | +0.0000 (0.0000) |
| Patience | −0.0202 (0.0023) | −0.0005 (0.0014) | +0.0002 (0.0007) |
| BEEM | −0.0054 (0.0023) | +0.0004 (0.0011) | −0.0000 (0.0002) |
| EEFP corrector (half B, vs confidence only on half B) | **+0.0039 (0.0024)** | +0.0002 (0.0004) | −0.0001 (0.0002) |
| Fixed exit | −0.0144 (0.0042) | −0.0009 (0.0021) | −0.0001 (0.0009) |

- No rule "helps" on validation under section 1.3. Confidence + stability's +0.0002 at 60% comes from two of five seeds and does not exceed its SD; by construction it can't be negative on validation.
- Agreement adds almost nothing at the same threshold because confident exits nearly always agree with the previous exit. Where it does change the exit (low budgets, below about 35% compute), it is slightly worse. A likely reason, not yet checked: requiring agreement spends compute on images that were already right, so less is left for the rest at the same budget.
- Patience and fixed exits are about 1.5–2 points worse at 40% but catch up by 60%, where accuracy has leveled off (see step 10).
- BEEM is about half a point worse than confidence only at 40% (worse on all five seeds) and level at 60% and 80%. Its score accumulates from exit 1, whose accuracy (0.76) is far below the later exits', so it rewards agreeing with weak early exits; that is a likely reason, not yet checked.
- The EEFP corrector is the only rule that "helps" on validation: +0.39 points at 40%, positive on all five seeds (+0.0001 to +0.0064). It is level at 60% and 80%. Its comparison uses half B only (3,000 images), so it is noisier than the others; test decides.
- Figure: results/figures/tuning_val_rules.png (macro-F1 against compute, and the paired difference from confidence only).

### Step 12: Freeze

- [x] Commit the settings, the definition of "helps" and the analysis code (frozen/, built by freeze.py from commit 1ae04aa)
- [x] Tag the commit (tag freeze)

*Done when:* nothing that affects results remains to be decided. (Met December 7, 2026, confirmed by Alex: grid-neighbor interpolation is the method of record, and "helps" stays as in section 1.3.)

**What is frozen** (frozen/, checked by SHA-256 in frozen/MANIFEST.json):
- settings.json: the recorded settings for all 7 rules (fixed exit, confidence only, patience, confidence + agreement, confidence + stability, BEEM, EEFP corrector) × 5 seeds × 3 budgets, including BEEM's validation weights; the budgets, with 60% primary; and the definition of "helps."
- The five trained correctors and the five network checkpoints (cnn_final_seed0–4). The test outputs must come from these checkpoints.
- final.py, the step 13 evaluation: it applies the frozen settings without retuning and compares every rule with confidence only on the same test images.

**Lena's learned exit selector (merged December 9, 2026, commit e5b09fc; tag freeze-2):** an optional, separate run in experimental/. It chooses an exit once, at exit 2, using boosted trees that predict each later exit's error, plus a margin that favors earlier exits. It is not part of the frozen comparison and does not enter step 13:
- It uses its own five CNNs and its own 48k/8k/2k/2k split of the training images (experiment branch, commit f85599c), not the frozen checkpoints or split seed 7. Its settings are pinned there by SHA-256.
- Its reporting images were already used in development, and it never opens the test split.
- Its result at the 60% ceiling (from its README): macro-F1 0.9095 at 51.7% compute, against 0.9096 at 48.9% for confidence stopping on the same CNNs. It falls short (tied accuracy, more compute). Its confidence reference was tuned as a compute ceiling, not by grid-neighbor interpolation, so it can't be compared directly with the table in step 11.
- Checked December 9, 2026: the merge changes only README.md, experimental/ and tests/test_learned_exit.py; every file in frozen/MANIFEST.json still matches; 128 of 128 tests pass. The step-12 freeze still holds, so frozen/ was not rebuilt. The tag freeze-2 marks the commit where the selector was fixed, before any test results were seen.

Analyses still to be written for section 5 (per-class F1, calibration, exit histograms, examples, latency) describe the frozen rules; they must not change any frozen setting or the definition of "helps." The validation-to-test gap and test compute are already computed by final.py.

### Step 13: Evaluate on test once

- [x] Run all seeds together with the frozen settings (December 9, 2026, on the Mac GPU; final.py verified the manifest first)
- [x] Save test logits so that plots can be rebuilt without another run (results/cnn_final_seed0–4_test_outputs.npz; results/final_test.json)
- [x] Report the compute reached on test, which will differ slightly from the target (40.0–40.5%, 60.0–60.6%, 80.0–80.2%)

*Done when:* results are saved. Do not retune afterward. (Met December 9, 2026. Lena's learned exit selector was left out; see step 12.)

**Test results, five seeds (macro-F1 mean (SD); paired difference from confidence only):**

| Rule | 40% | 60% (primary) | 80% |
|---|--:|--:|--:|
| Confidence only | 0.8945 (0.0039) | 0.8984 (0.0038) | 0.8986 (0.0039) |
| Confidence + agreement | −0.0001 (0.0002) | −0.0000 (0.0000) | +0.0000 (0.0000) |
| Confidence + stability | −0.0001 (0.0001) | −0.0000 (0.0002) | +0.0000 (0.0000) |
| Patience | −0.0168 (0.0006) | −0.0001 (0.0005) | +0.0005 (0.0004), helps |
| BEEM | −0.0032 (0.0015) | +0.0004 (0.0007) | −0.0001 (0.0001) |
| EEFP corrector | **+0.0033 (0.0007), helps** | +0.0002 (0.0002) | +0.0000 (0.0000) |
| Fixed exit | −0.0122 (0.0028) | +0.0001 (0.0020) | +0.0006 (0.0009) |

- Answer to the research question: no. Neither agreement nor stability helps at any budget; both are within 0.0001 of confidence only.
- No rule helps at the primary 60% budget.
- The EEFP corrector helps at 40% on test, as it did on validation (+0.33 points, against +0.39 on validation). It is a learned rule, reported separately (section 1.2).
- Patience meets the definition at 80% by a hair (+0.0005 against an SD of 0.0004). This is a secondary budget, the gain is 0.05 points, and validation showed +0.0002 (0.0007), so treat it as noise that passed the test, not a finding.
- Test macro-F1 is about 1 point lower than validation for confidence only at every budget (gap −0.010 to −0.011); compute reached on test is within 0.6 points of each budget.

### Step 14: Measure latency

- [x] Time true sequential inference on CPU, one image at a time (latency.py; 1 thread, the same 1,000 test images for every seed, Apple M5 Max, December 9, 2026)
- [x] Repeat the timings and report their spread (5 timed passes in random order after a warm-up)
- [x] Confirm the exits match those computed from saved logits (all 215,000 timed image runs match the frozen rules on both the saved Mac-GPU test logits and a CPU forward pass)

*Done when:* latency is reported separately from multiply-adds. (Met December 9, 2026: results/latency.json; 139 of 139 tests pass.)

**CPU latency, ms per image, mean over five seeds** (SD across seeds was at most 0.004 ms and SD across passes at most 0.002 ms). Each budget mixes its two frozen settings with the frozen weight w.

| | 40% | 60% (primary) | 80% |
|---|--:|--:|--:|
| Fixed exit | 0.128 | 0.174 | 0.219 |
| Confidence only | 0.230 | 0.341 | 0.447 |
| Confidence + agreement | 0.233 | 0.347 | 0.455 |
| Confidence + stability | 0.235 | 0.352 | 0.460 |
| Patience | 0.247 | 0.368 | 0.486 |
| BEEM | 0.246 | 0.378 | 0.498 |
| EEFP corrector | 0.269 | 0.405 | 0.525 |

References: full model in one pass with all ten heads 0.426 ms; fixed exit 10 (blocks and one head) 0.265 ms; sequential inference that never stops early (checks every head, no rule work) 0.505 ms.

- Multiply-adds do not predict latency at batch size 1 on a CPU. The ten heads are 0.06% of multiply-adds but take about 0.16 ms (full model 0.426 against exit 10 alone 0.265 ms), and the step-by-step loop adds about another 0.08 ms. Small per-step costs dominate.
- So adaptive rules save time only against sequential inference that checks every head: confidence only at 60% takes 68% of never-stop time. Against plain exit 10, every adaptive rule is slower at 60% and 80% (confidence only 1.29× and 1.69×). At 40%, every rule except the EEFP corrector (1.02×) is faster.
- Among the rules, the ordering follows their extra work: agreement and stability add 1–3% to confidence only, patience and BEEM 7–11%, and the EEFP corrector 17–19% (its small MLPs run in numpy at every exit).
- These times come from a Python implementation on one computer. A compiled or batched version would shrink the overheads, so this table describes this implementation, not the rules in general.

### Step 15: Analyze and write up

- [ ] Produce the outputs in section 5
- [ ] Answer the research question, including if the answer is negative
- [ ] Update the README with reproduction commands and the AI-use statement

*Done when:* the poster draft's figures and tables can be regenerated from saved results.

---

## 4. Phase C: before the poster session

- [ ] Polish figures and text
- [ ] Check every number on the poster against the saved results
- [ ] Rehearse, including how each rule works and why the result came out as it did

---

## 5. Results to collect

| Done | Output | What it answers |
|:-:|---|---|
| ☐ | **Main plot:** macro-F1 and accuracy vs. compute, one curve per rule, mean ± SD | The research question |
| ☐ | Table at 40%, 60% and 80% compute with paired differences | Whether a rule helps |
| ☐ | Accuracy and macro-F1 per exit | Whether there is a tradeoff |
| ☐ | Exit histogram per rule | Where the savings come from |
| ☐ | Per-class F1 and Shirt vs. T-shirt/top confusions | The hypothesis about similar categories |
| ☐ | Validation-to-test gap in performance and compute | Whether thresholds generalize |
| ☐ | Calibration error per exit | Whether confidence is trustworthy |
| ◐ | EEFP score for exits 1–9 (proposed addition; validation done, see below) | Whether confidence signals when stopping is right |
| ☐ | Examples each rule gets right or wrong | The prediction-inspection sanity check |
| ☐ | Latency table | Real speed, separate from multiply-adds |

The EEFP score (Kubaty et al.) needs no extra training. It is the AUROC of confidence against the target "this exit is correct, or no later exit will be." It is undefined at exit 10, where that target is always true.

**EEFP on validation half B, five seeds (December 7, 2026), mean (SD):**

| Exit | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Share of images where stopping is right | 0.816 | 0.868 | 0.899 | 0.950 | 0.974 | 0.986 | 0.991 | 0.995 | 0.997 |
| EEFP, top-class confidence | 0.826 (0.012) | 0.856 (0.012) | 0.873 (0.005) | 0.920 (0.012) | 0.947 (0.003) | 0.962 (0.003) | 0.973 (0.005) | 0.978 (0.003) | 0.980 (0.006) |
| EEFP, corrector | | 0.862 (0.010) | 0.874 (0.005) | 0.921 (0.012) | 0.945 (0.004) | 0.956 (0.005) | 0.959 (0.018) | 0.957 (0.031) | 0.976 (0.003) |

- Plain confidence already ranks good and bad places to stop well, which helps explain why agreement and stability add so little.
- The corrector scores slightly higher at exit 2 (+0.006) and lower from exit 5 on, where fewer than 3% of images (under 80 of 3,000) are bad places to stop, too few to learn from. Its gain at the 40% budget probably comes from the early exits, where most images stop at that budget (not yet checked).

---

## 6. Division of work

The earlier Partner A / Partner B split was dropped (December 7, 2026). Work goes through the steps in order. BEEM was built before the freeze so it is part of the main comparison.

---

## 7. Fallbacks

| If | Then |
|---|---|
| All exits perform about the same | Switch to a small 2D CNN and recheck that the compute targets are reachable (**used** November 22, 2026: the MLP's exits were flat; the CNN passed) |
| The rules are indistinguishable | Report a negative result and explain it with calibration and per-class analysis |
| Thresholds don't transfer to test images | Make that the question: hand-tuned thresholds vs. simple risk control (Jazbec et al.). Report it as a follow-up chosen after seeing test results |
| Time runs short | Drop BEEM, then latency. Keep all five seeds |

---

## 8. Corrections to the submitted document

The submitted documents will not be revised; the final product is a poster. Mention these where relevant on the poster or verbally at the session.

- [ ] **Fallback section:** change "1D CNN" to "2D CNN," remove "add Fashion-MNIST" (now circular) and change "participants" to "images." These are left over from the earlier activity-recognition plan.
- [ ] **Page 13:** revise or remove "The five sources" table, which addresses the authors as "your project" and omits Xiao et al.
- [ ] **Zhou annotation:** t counts unchanged transitions, so t+1 layers must agree.
- [ ] **Jazbec annotation:** the naive method does not guarantee the risk limit (CRC and UCB do, under their assumptions). "UBC" should be "UCB." The paper uses one threshold shared by all exits.
