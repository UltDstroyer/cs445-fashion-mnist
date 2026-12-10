"""Final figures from the saved results (plan step 15).

Everything comes from saved results; no model is run and nothing is tuned:
    frozen/settings.json                         the frozen settings (step 12)
    results/cnn_final_seed0-4_test_outputs.npz   the one-time test outputs (step 13)
    results/final_test.json                      the step-13 summary
    results/latency.json                         the CPU timings (step 14)
    data/                                        test-image pixels, for the example images only

    python final_figures.py

writes final_figures/<name>.png (300 dpi) and final_figures/<name>.csv (the plotted numbers)
for every figure. The folder is tracked by git so both authors can use the figures.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

import corrector  # noqa: E402
from exit_outputs import exit_metrics, load_exit_outputs  # noqa: E402
from final import verify_manifest  # noqa: E402
from freeze import FROZEN  # noqa: E402
from tune import RULES_BY_NAME  # noqa: E402

REPO_URL = "https://github.com/UltDstroyer/cs445-fashion-mnist"
SEEDS = ["0", "1", "2", "3", "4"]
BUDGETS = ["0.4", "0.6", "0.8"]
ADAPTIVE = ["confidence", "agreement", "stability", "patience", "beem", "corrector"]
LABELS = {"fixed": "Fixed exit", "confidence": "Confidence only", "agreement": "Confidence + agreement",
          "stability": "Confidence + stability", "patience": "Patience", "beem": "BEEM",
          "corrector": "EEFP corrector"}
# Reference palette, categorical slots 1-6 in their fixed order (validated: adjacent CVD and
# normal-vision separation pass; four slots are below 3:1 on white, so every chart labels rules
# directly). Colour follows the rule in every figure. Fixed exits are a neutral reference.
COLOR = {"confidence": "#257de0", "agreement": "#f47230", "stability": "#00b894", "patience": "#f2a600",
         "beem": "#ee7fac", "corrector": "#008a17", "fixed": "#898781"}
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#191919", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
GOOD, BAD = "#0a7d25", "#c62828"  # right / wrong, always shown with a mark as well
SEQUENTIAL = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SHORT = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
FONT = "Arial"  # on both macOS and Windows, so the figures look the same for both authors

# Figure text sizes (points at the printed size).
TICK, LABEL, SMALL = 22, 24, 20


# ---------------------------------------------------------------- data

def mixed_runs(probabilities, point):
    """The two frozen settings of one operating point: [(weight, exits), (weight, exits)]."""
    rule = RULES_BY_NAME[point["_rule"]]
    w = point["weight"]
    return [(1 - w, rule.exits(probabilities, point["lower"]["setting"])),
            (w, rule.exits(probabilities, point["upper"]["setting"]))]


def class_f1(labels, predicted, k=10):
    f1 = np.zeros(k)
    for c in range(k):
        tp = ((predicted == c) & (labels == c)).sum()
        denominator = (predicted == c).sum() + (labels == c).sum()
        f1[c] = 2 * tp / denominator if denominator else 0.0
    return f1


def calibration_error(probabilities, labels, bins=15):
    """Expected calibration error with equal-width confidence bins."""
    confidence, predicted = probabilities.max(-1), probabilities.argmax(-1)
    error = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            error += inside.mean() * abs((predicted[inside] == labels[inside]).mean() - confidence[inside].mean())
    return error


def load_data(results=Path("results"), frozen=FROZEN):
    verify_manifest(frozen)
    settings = json.loads((frozen / "settings.json").read_text())
    final = json.loads((results / "final_test.json").read_text())
    latency = json.loads((results / "latency.json").read_text())
    outputs = {}
    for seed in SEEDS:
        o = load_exit_outputs(results / f"cnn_final_seed{seed}_test_outputs.npz")
        if o.metadata.get("split") != "test" or str(o.metadata["training_config"]["seed"]) != seed:
            raise SystemExit(f"unexpected test outputs for seed {seed}")
        outputs[seed] = o
    first = outputs["0"]
    d = {"settings": settings, "final": final["summary"], "latency": latency["summary"],
         "class_names": first.metadata["class_names"], "images": len(first.labels),
         "fixed_compute": first.compute_profile().fractions(all_heads=False)}

    per_exit_f1, per_exit_acc, ece, eefp = [], [], [], []
    hist = {(n, b): [] for n in ADAPTIVE for b in BUDGETS}
    perclass = {(n, b): [] for n in ADAPTIVE for b in BUDGETS}
    mixups = {(n, b): [] for n in ADAPTIVE for b in BUDGETS}
    agree_at_stop = {b: [] for b in BUDGETS}
    overthink, right_early = [], []
    for seed, o in outputs.items():
        p, y = o.probabilities(), o.labels
        m = exit_metrics(o.logits, y)
        per_exit_f1.append(m["exit_macro_f1"])
        per_exit_acc.append(m["exit_accuracy"])
        ece.append([calibration_error(p[:, k], y) for k in range(p.shape[1])])
        eefp.append(corrector.eefp(p.max(-1), corrector.stop_targets(p, y)))  # exits 1-9
        correct = p.argmax(-1) == y[:, None]
        overthink.append(float((~correct[:, -1] & correct[:, 1:-1].any(1)).mean()))
        right_early.append(float((~correct[:, -1] & correct[:, 1]).mean()))
        classes = p.argmax(-1)
        for n in ADAPTIVE:
            for b in BUDGETS:
                point = {**settings["per_seed"][seed][n]["budgets"][b], "_rule": n}
                h, f, mix = np.zeros(10), np.zeros(10), 0.0
                for w, exits in mixed_runs(p, point):
                    predicted = classes[np.arange(len(y)), exits - 1]
                    h += w * np.bincount(exits, minlength=11)[1:] / len(y)
                    f += w * class_f1(y, predicted)
                    shirt, tshirt = SHORT.index("Shirt"), SHORT.index("T-shirt")
                    mix += w * (((y == shirt) & (predicted == tshirt)) | ((y == tshirt) & (predicted == shirt))).sum()
                    if n == "confidence":
                        early = exits < 10
                        same = classes[np.arange(len(y)), exits - 1] == classes[np.arange(len(y)), exits - 2]
                        agree_at_stop[b].append(w * same[early].mean())
                hist[(n, b)].append(h)
                perclass[(n, b)].append(f)
                mixups[(n, b)].append(mix)
    for b in BUDGETS:  # each seed contributed two weighted parts
        parts = agree_at_stop[b]
        agree_at_stop[b] = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
    d.update(per_exit_f1=np.array(per_exit_f1), per_exit_acc=np.array(per_exit_acc), ece=np.array(ece),
             eefp=np.array(eefp, dtype=float), hist={k: np.mean(v, 0) for k, v in hist.items()},
             perclass={k: np.array(v) for k, v in perclass.items()},
             mixups={k: float(np.mean(v)) for k, v in mixups.items()},
             agree_at_stop={b: float(np.mean(v)) for b, v in agree_at_stop.items()},
             overthink=float(np.mean(overthink)), right_early=float(np.mean(right_early)))
    d["examples"] = pick_examples(outputs["0"])
    d["shirt_tshirt_images"] = int(sum((first.labels == SHORT.index(c)).sum() for c in ("Shirt", "T-shirt")))
    return d


def pick_examples(o, count=3):
    """Seed-0 test images that are right at exits 2-5 and wrong at exit 10, one per class."""
    p, y = o.probabilities(), o.labels
    classes = p.argmax(-1)
    correct = classes == y[:, None]
    candidates = np.flatnonzero(correct[:, 1:5].all(1) & ~correct[:, -1])
    chosen, seen = [], set()
    for i in candidates:
        if y[i] not in seen:
            chosen.append(int(i))
            seen.add(int(y[i]))
        if len(chosen) == count:
            break
    return [{"index": int(o.image_indices[i]), "label": int(y[i]), "classes": classes[i].tolist(),
             "confidence": p[i].max(-1).tolist()} for i in chosen]


def test_pixels(indices):
    import torch  # noqa: F401  (data.py needs torchvision's reader)
    from data import get_image_splits
    checkpoint_config = json.loads(Path("results/cnn_final_seed0_test_outputs.json").read_text())["data_config"]
    splits = get_image_splits(Path(checkpoint_config["data_dir"]), False, checkpoint_config["val_size"],
                              checkpoint_config["split_seed"], download=False)
    return {i: splits.test_x[i, 0] for i in indices}


# ---------------------------------------------------------------- figure helpers

def setup():
    plt.rcParams.update({"font.family": FONT, "font.size": TICK, "axes.titlesize": LABEL,
                         "axes.labelsize": LABEL, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
                         "axes.edgecolor": AXIS, "text.color": INK, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "svg.fonttype": "none"})


def style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=1.2)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.5)
    ax.tick_params(length=0, pad=8)


def save(fig, out: Path, name: str, rows: list[list]):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    with (out / f"{name}.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows(rows)
    return out / f"{name}.png"


def pts(x):
    return 100 * x  # macro-F1 points


# ---------------------------------------------------------------- figures

def fig_examples(d, out, size):
    pixels = test_pixels([e["index"] for e in d["examples"]])
    fig = plt.figure(figsize=size)
    rows = [["test_image", "true_class"] + [f"exit{k}" for k in range(1, 11)]]
    n = len(d["examples"])
    left, image_w, gap = 0.01, 0.13, 0.025
    cells_left, cells_right = left + image_w + gap, 0.99
    cell_w = (cells_right - cells_left) / 10
    top_pad = 0.11
    row_h = (1 - top_pad) / n
    for k in range(10):
        fig.text(cells_left + (k + 0.5) * cell_w, 1 - 0.045, f"{k + 1}", ha="center", va="center",
                 fontsize=SMALL, color=INK_2)
    fig.text(cells_left - 0.01, 1 - 0.045, "exit", ha="right", va="center", fontsize=SMALL, color=INK_2)
    for r, e in enumerate(d["examples"]):
        y0 = 1 - top_pad - (r + 1) * row_h
        ax = fig.add_axes([left, y0 + 0.06 * row_h, image_w, 0.88 * row_h])
        ax.imshow(pixels[e["index"]], cmap="gray_r", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(AXIS)
        true = e["label"]
        fig.text(cells_left, y0 + 0.83 * row_h, f"{SHORT[true]}: exit 10 says {SHORT[e['classes'][-1]]}",
                 fontsize=SMALL + 2, color=INK, va="center", fontweight="bold")
        for k, c in enumerate(e["classes"]):
            right = c == true
            x = cells_left + k * cell_w
            fig.patches.append(Rectangle((x + 0.003, y0 + 0.12 * row_h), cell_w - 0.006, 0.52 * row_h,
                                         transform=fig.transFigure, facecolor=GOOD if right else BAD,
                                         alpha=0.14, edgecolor=GOOD if right else BAD, linewidth=1.5))
            fig.text(x + cell_w / 2, y0 + 0.38 * row_h, "✓" if right else "✗", ha="center", va="center",
                     fontsize=SMALL + 8, fontfamily="DejaVu Sans", color=GOOD if right else BAD, fontweight="bold")
        rows.append([e["index"], SHORT[true]] + [SHORT[c] for c in e["classes"]])
    return save(fig, out, "examples_overthinking", rows)


def fig_classes(d, out, size):
    """One test image per class, with its name."""
    o = load_exit_outputs(Path("results/cnn_final_seed0_test_outputs.npz"))
    picks = [int(np.flatnonzero(o.labels == c)[0]) for c in range(10)]
    pixels = test_pixels([int(o.image_indices[i]) for i in picks])
    fig = plt.figure(figsize=size)
    w = 1 / 10
    for c, i in enumerate(picks):
        ax = fig.add_axes([c * w + 0.008, 0.27, w - 0.016, 0.72])
        ax.imshow(pixels[int(o.image_indices[i])], cmap="gray_r", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(AXIS)
        fig.text(c * w + w / 2, 0.12, SHORT[c], ha="center", va="center", fontsize=15, color=INK_2)
    return save(fig, out, "classes", [["class", "test_image"]] + [[SHORT[c], int(o.image_indices[i])]
                                                                    for c, i in enumerate(picks)])


def fig_network(d, out, size):
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100), ax.set_ylim(0, 40)
    ax.axis("off")
    compute = d["fixed_compute"]
    x0, step, bw, by, bh = 14.5, 8.4, 6.2, 20, 9
    box = dict(boxstyle="round,pad=0.25,rounding_size=0.8", linewidth=2)
    ax.add_patch(FancyBboxPatch((0.6, by), 9.6, bh, **box, facecolor="#f0f0ee", edgecolor=AXIS))
    ax.text(5.4, by + bh / 2, "image\n28×28", ha="center", va="center", fontsize=SMALL - 2, color=INK_2)
    for k in range(10):
        x = x0 + k * step
        ax.add_patch(FancyBboxPatch((x, by), bw, bh, **box, facecolor="#dceafb", edgecolor="#2370cd"))
        ax.text(x + bw / 2, by + bh / 2, str(k + 1), ha="center", va="center", fontsize=SMALL + 2,
                color=INK, fontweight="bold")
        start = (x - step + bw + 0.3) if k else 10.8
        ax.add_patch(FancyArrowPatch((start, by + bh / 2), (x - 0.3, by + bh / 2), arrowstyle="-|>",
                                     mutation_scale=18, linewidth=2, color=MUTED))
        ax.add_patch(FancyArrowPatch((x + bw / 2, by - 0.3), (x + bw / 2, 12.8), arrowstyle="-|>",
                                     mutation_scale=14, linewidth=1.8, color=MUTED))
        ax.add_patch(FancyBboxPatch((x - 0.2, 6.5), bw + 0.4, 5.6, **box, facecolor=SURFACE, edgecolor=INK_2))
        ax.text(x + bw / 2, 9.3, f"{compute[k]:.0%}", ha="center", va="center", fontsize=16, color=INK)
    ax.text(x0 - 0.8, 9.3, "exit\nhead", ha="right", va="center", fontsize=17, color=INK_2)
    for (a, b, label) in ((0, 2, "16 channels, 14×14"), (3, 9, "32 channels, 7×7")):
        xa, xb = x0 + a * step, x0 + b * step + bw
        ax.plot([xa, xb], [by + bh + 2.2] * 2, color=INK_2, linewidth=1.8)
        ax.text((xa + xb) / 2, by + bh + 4.4, label, ha="center", va="center", fontsize=17, color=INK_2)
    ax.text(50, 2.2, "% = share of the full model's multiply-adds used to reach that exit",
            ha="center", va="center", fontsize=17, color=INK_2)
    return save(fig, out, "network", [["exit", "cumulative_compute"]] + [[k + 1, compute[k]] for k in range(10)])


def fig_tradeoff(d, out, size):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.95, bottom=0.17)
    style(ax, grid="both")
    x = 100 * d["fixed_compute"]
    mean, sd = pts(d["per_exit_f1"].mean(0)), pts(d["per_exit_f1"].std(0, ddof=1))
    ax.fill_between(x, mean - sd, mean + sd, color=COLOR["fixed"], alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=COLOR["fixed"], linewidth=3, zorder=3, label="Fixed exits 1–10")
    ax.plot(x, mean, "o", color=COLOR["fixed"], markersize=9, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
    for k, offset in ((0, (14, -6)), (1, (-20, 14)), (3, (-30, 16)), (5, (-10, 16)), (9, (-70, 16))):
        ax.annotate(f"exit {k + 1}", (x[k], mean[k]), xytext=offset, textcoords="offset points",
                    fontsize=SMALL - 2, color=INK_2, ha="left" if offset[0] > 0 else "right"
                    if k == 0 else "center")
    rows = [["series", "budget_or_exit", "compute", "macro_f1_mean", "macro_f1_sd"]]
    rows += [["fixed exit", k + 1, d["fixed_compute"][k], mean[k] / 100, sd[k] / 100] for k in range(10)]
    order = ["patience", "beem", "corrector", "stability", "agreement", "confidence"]  # confidence drawn on top
    markers = {"confidence": "o", "agreement": "s", "stability": "D", "patience": "^", "beem": "v", "corrector": "P"}
    for n in order:
        r = [d["final"][n][b] for b in BUDGETS]
        cx = [100 * v["compute_mean"] for v in r]
        cy = [pts(v["macro_f1_mean"]) for v in r]
        ax.plot(cx, cy, markers[n], color=COLOR[n], markersize=15 if n == "confidence" else 13,
                markeredgecolor=INK if n == "confidence" else SURFACE, markeredgewidth=1.5,
                label=LABELS[n], zorder=6 if n == "confidence" else 5, linestyle="none")
        rows += [[LABELS[n], b, v["compute_mean"], v["macro_f1_mean"], v["macro_f1_sd"]] for b, v in zip(BUDGETS, r)]
    for b in BUDGETS:
        ax.axvline(100 * float(b), color=AXIS, linewidth=1.5, linestyle=(0, (4, 4)), zorder=1)
    ax.set_xlim(5, 103)
    ax.set_ylim(74, 91.5)
    ax.set_xlabel("compute (% of the full model's multiply-adds)")
    ax.set_ylabel("test macro-F1 (%)")
    handles, labels = ax.get_legend_handles_labels()
    first = ["Confidence only", "Confidence + agreement", "Confidence + stability", "Patience", "BEEM",
             "EEFP corrector", "Fixed exits 1–10"]
    pick = [labels.index(name) for name in first]
    ax.legend([handles[i] for i in pick], first, loc="lower right", fontsize=SMALL - 1, frameon=True,
              facecolor=SURFACE, edgecolor=GRID, handletextpad=0.4, borderpad=0.6, labelspacing=0.4)
    return save(fig, out, "tradeoff_test", rows)


def fig_differences(d, out, size):
    rules = ["agreement", "stability", "patience", "beem", "corrector"]
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True, sharex=True)
    fig.subplots_adjust(left=0.30, right=0.985, top=0.86, bottom=0.2, wspace=0.08)
    rows = [["rule", "budget", "diff_mean", "diff_sd", "helps"]]
    lim = (-2.1, 0.9)
    for ax, b in zip(axes, BUDGETS):
        style(ax, grid="x")
        ax.axvline(0, color=INK_2, linewidth=2, zorder=2)
        for i, n in enumerate(rules):
            r = d["final"][n][b]
            m, s = pts(r["diff_vs_confidence_mean"]), pts(r["diff_vs_confidence_sd"])
            yy = len(rules) - 1 - i
            ax.errorbar(m, yy, xerr=s, fmt="o", color=COLOR[n], markersize=13, elinewidth=3, capsize=6,
                        markeredgecolor=INK if r["helps"] else SURFACE, markeredgewidth=2 if r["helps"] else 1.5,
                        zorder=4)
            text = "0.00" if abs(m) < 0.005 else f"{m:+.2f}"
            ax.text(m, yy - 0.42, text + (" ✔" if r["helps"] else ""), fontsize=SMALL - 3, ha="center",
                    va="center", color=INK, fontweight="bold" if r["helps"] else "normal",
                    fontfamily=[FONT, "DejaVu Sans"],
                    bbox=dict(boxstyle="square,pad=0.08", facecolor=SURFACE, edgecolor="none"), zorder=5)
            rows.append([LABELS[n], b, r["diff_vs_confidence_mean"], r["diff_vs_confidence_sd"], r["helps"]])
        ax.set_title(f"{float(b):.0%}" + (" (primary)" if b == "0.6" else ""), fontsize=LABEL - 1,
                     color=INK, pad=12, fontweight="bold" if b == "0.6" else "normal")
        ax.set_xlim(*lim)
        ax.set_xticks([-2, -1, 0])
    axes[0].set_yticks(range(len(rules)))
    axes[0].set_yticklabels([LABELS[n] for n in reversed(rules)])
    axes[0].set_ylim(-0.75, len(rules) - 0.4)
    fig.text(0.64, 0.03, "difference from confidence only (macro-F1 points; mean ± SD, 5 seeds)",
             ha="center", fontsize=SMALL - 2, color=INK_2)
    return save(fig, out, "differences_test", rows)


def fig_exit_histogram(d, out, size, budget="0.4"):
    rules = ADAPTIVE
    data = np.array([d["hist"][(n, budget)][1:] for n in rules])  # exits 2-10
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.33, right=0.99, top=0.9, bottom=0.14)
    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    ax.imshow(data, cmap=cmap, vmin=0, vmax=0.5, aspect="auto")
    for i in range(len(rules)):
        for j in range(9):
            v = data[i, j]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=SMALL - 2,
                    color=SURFACE if v > 0.25 else INK)
    ax.set_xticks(range(9))
    ax.set_xticklabels([str(k) for k in range(2, 11)])
    ax.set_yticks(range(len(rules)))
    ax.set_yticklabels([LABELS[n] for n in rules])
    ax.set_xlabel("exit where the image stops")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, 9), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rules)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="minor", length=0)
    rows = [["rule"] + [f"exit{k}" for k in range(2, 11)]] + [[LABELS[n]] + list(r) for n, r in zip(rules, data)]
    return save(fig, out, f"exit_histogram_{budget}", rows)


def fig_reliability(d, out, size):
    fig, (a, b) = plt.subplots(1, 2, figsize=size)
    fig.subplots_adjust(left=0.1, right=0.985, top=0.83, bottom=0.25, wspace=0.32)
    exits = np.arange(1, 11)
    for ax in (a, b):
        style(ax)
    m, s = d["ece"].mean(0), d["ece"].std(0, ddof=1)
    a.plot(exits, m, color=COLOR["confidence"], linewidth=3)
    a.errorbar(exits, m, yerr=s, fmt="o", color=COLOR["confidence"], markersize=9, elinewidth=2,
               markeredgecolor=SURFACE)
    a.set_title("calibration error\n(lower = better)", fontsize=SMALL, color=INK, pad=10)
    a.set_ylim(0, 0.08)
    a.set_xticks([1, 4, 7, 10])
    a.set_xlabel("exit", fontsize=SMALL)
    e, es = np.nanmean(d["eefp"], 0), np.nanstd(d["eefp"], 0, ddof=1)
    b.plot(exits[:-1], e, color=COLOR["confidence"], linewidth=3)
    b.errorbar(exits[:-1], e, yerr=es, fmt="o", color=COLOR["confidence"], markersize=9, elinewidth=2,
               markeredgecolor=SURFACE)
    b.set_title("EEFP of confidence\n(higher = better)", fontsize=SMALL, color=INK, pad=10)
    b.set_ylim(0.8, 1.0)
    b.set_xticks([1, 3, 5, 7, 9])
    b.set_xlabel("exit", fontsize=SMALL)
    rows = [["exit", "ece_mean", "ece_sd", "eefp_mean", "eefp_sd"]]
    rows += [[k + 1, m[k], s[k], e[k] if k < 9 else "", es[k] if k < 9 else ""] for k in range(10)]
    return save(fig, out, "reliability_test", rows)


def fig_latency(d, out, size, budget="0.6"):
    lat = d["latency"]
    rules = ["fixed"] + ADAPTIVE
    values = [lat["rules"][n][budget]["ms_mean"] for n in rules]
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.33, right=0.97, top=0.8, bottom=0.17)
    style(ax, grid="x")
    yy = np.arange(len(rules))[::-1]
    ax.barh(yy, values, height=0.62, color=[COLOR[n] for n in rules], edgecolor=SURFACE, linewidth=2)
    for y, v in zip(yy, values):
        ax.text(v + 0.006, y, f"{v:.2f}", va="center", fontsize=SMALL - 2, color=INK)
    for key, label, dy in (("fixed_exit_10", "exit 10 only", 0), ("never_stop", "never stop early", 0)):
        v = lat[key]["ms_mean"]
        ax.axvline(v, color=INK_2, linewidth=2, linestyle=(0, (5, 4)), zorder=1)
        ax.text(v, len(rules) - 0.35 + dy, f"{label}\n{v:.2f} ms", ha="center", va="bottom", fontsize=SMALL - 3,
                color=INK_2)
    ax.set_yticks(yy)
    ax.set_yticklabels([LABELS[n] for n in rules])
    ax.set_xlim(0, 0.62)
    ax.set_xlabel("ms per image (CPU, one image at a time)", fontsize=SMALL)
    rows = [["rule", "budget", "ms_mean"]] + [[LABELS[n], budget, v] for n, v in zip(rules, values)]
    rows += [["exit 10 only", "", lat["fixed_exit_10"]["ms_mean"]], ["never stop", "", lat["never_stop"]["ms_mean"]],
             ["full model, all heads", "", lat["full_model"]["ms_mean"]]]
    return save(fig, out, f"latency_{budget}", rows)


def fig_perclass(d, out, size, budget="0.6"):
    f = d["perclass"][("confidence", budget)]
    m, s = f.mean(0), f.std(0, ddof=1)
    order = np.argsort(m)
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.9, bottom=0.14)
    style(ax, grid="x")
    colors = [COLOR["confidence"] if SHORT[c] in ("Shirt", "T-shirt") else "#b6d5f8" for c in order]
    ax.barh(range(10), pts(m[order]), xerr=pts(s[order]), color=colors, height=0.65, edgecolor=SURFACE,
            error_kw={"elinewidth": 2, "ecolor": INK_2})
    for i, c in enumerate(order):
        ax.text(pts(m[c] + s[c]) + 0.8, i, f"{pts(m[c]):.1f}", va="center", fontsize=SMALL - 3)
    ax.set_yticks(range(10))
    ax.set_yticklabels([SHORT[c] for c in order])
    ax.set_xlim(60, 104)
    ax.set_xlabel(f"test F1 (%), confidence only at {float(budget):.0%}", fontsize=SMALL)
    rows = [["class", "f1_mean", "f1_sd"]] + [[SHORT[c], m[c], s[c]] for c in range(10)]
    return save(fig, out, f"per_class_f1_{budget}", rows)


def make_figures(d, out):
    setup()
    return {
        "examples": fig_examples(d, out, (10, 4.2)),
        "classes": fig_classes(d, out, (12, 1.8)),
        "network": fig_network(d, out, (12, 3.8)),
        "tradeoff": fig_tradeoff(d, out, (11, 6.5)),
        "differences": fig_differences(d, out, (12, 5.2)),
        "exits": fig_exit_histogram(d, out, (11, 5.2)),
        "reliability": fig_reliability(d, out, (12, 4.6)),
        "latency": fig_latency(d, out, (11, 5.6)),
        "perclass": fig_perclass(d, out, (10, 6)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("final_figures"))
    args = p.parse_args(argv)
    for name, path in make_figures(load_data(), args.out).items():
        print(f"{name:12s} {path}")


if __name__ == "__main__":
    main()
