# Optional learned exit selector — falls short

Status: **falls short of the standard confidence-stopping reference**. This is
an isolated optional model run, not the default or a replacement for the frozen
experiment. It chooses an exit once using a boosted error predictor and an
early-exit margin. It needs no additional inference dependencies.

On the archived run's same five CNNs and development images, at a 60% compute
ceiling:

| Method | Macro-F1 | Actual compute |
|---|---:|---:|
| Learned selector with margin | 0.9095 | 51.70% |
| Confidence stopping | 0.9096 | 48.94% |

Accuracy was essentially tied, while confidence used less computation. The
archived single-image CPU implementation also took about 4.23 ms/image versus
1.00 ms/image for confidence. No accuracy-superiority claim is supported.

These exploratory results use the archived 48k/8k/2k/2k training/selector/tuning/
reporting split and its fresh CNNs, rather than main's frozen checkpoints. The
reporting images had already been used in development. The official test set was
not opened. Full training, tuning, diagnostics and results remain at the
[pinned experiment](https://github.com/UltDstroyer/cs445-fashion-mnist/tree/f85599c3faded4069103147a7ba9d375469a9d08/experiments/early_exit_margin).

## Separate model run

Run from the repository root after installing `requirements.txt`. Keep assets
and generated results in the already ignored `results/` directory. Export only
the required artifacts from the pinned experiment commit:

```sh
git fetch origin experiment/boosted-exit-router
mkdir -p results/exit_selector_assets
git archive f85599c3faded4069103147a7ba9d375469a9d08 \
  experiments/router_study/protocol.json \
  'experiments/router_study/seed*/backbone.pt' \
  'experiments/boosted_exit_router/seed*/deeper_100.json' \
  experiments/early_exit_margin/selection_manifest.json \
  'experiments/early_exit_margin/seed*/margin_selection.json' \
  'experiments/early_exit_margin/seed*/tuning.json' \
  | tar -x -C results/exit_selector_assets
python -m experimental.learned_exit
```

The original training IDX files must already exist under
`data/vision/FashionMNIST/raw`; override `--data-dir` if needed. This runner
opens only the two training files and evaluates the recorded development subset.
It never downloads data, fits weights, tunes thresholds or opens the test split.

The output `results/optional_learned_exit.json` includes the learned selector and
confidence reference on identical CNNs/images, with classification accuracy,
macro-F1 and charged multiply-adds. CPU inference reuses the prefix and skips
unneeded heads. Tree branch comparisons and memory/control overhead are not MACs;
the timing numbers above belong to the archived benchmark, not a new timing claim.
`--budget` accepts 0.4, 0.6 or 0.8; `--seeds 0` runs one saved model. Existing
outputs are not overwritten; use `--out` for another run.

No trained binaries, generated reports or research sweep frameworks are added
to main. Only this compact runtime, focused tests and documentation are retained.
