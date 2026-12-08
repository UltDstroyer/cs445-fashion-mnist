"""Figures from saved validation outputs (no model or images needed).

    python plots.py exits --series CNN=results/cnn_val_outputs.npz [--series MLP=...] [--logistic ...]
        Validation macro-F1 and accuracy at every exit (the step-8 gate figure).
    python plots.py confidence results/cnn_val_baselines.json
        Macro-F1 against compute for the fixed exits and confidence-only stopping.
    python plots.py rules results/tuning_val.json
        Every rule's macro-F1 against compute (mean and SD over seeds) and its paired
        difference from confidence only, from tune.py.

Each figure is saved as a PNG with a CSV of the plotted numbers next to it.
Outputs from the test split are refused unless --final-test is given.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from exit_outputs import exit_metrics, load_exit_outputs  # noqa: E402

# Reference palette (light mode): categorical slots 1-2, ink and chrome.
SERIES = ["#2a78d6", "#eb6834"]
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BUDGETS = (0.4, 0.6, 0.8)
# Adaptive rules take the reference palette's first six categorical slots, in this
# fixed order; fixed exits are a neutral reference line.
RULE_STYLE = {
    "fixed": ("Fixed exit", MUTED),
    "confidence": ("Confidence only", "#257de0"),
    "patience": ("Patience", "#f47230"),
    "agreement": ("Confidence + agreement", "#00b894"),
    "stability": ("Confidence + stability", "#f2a600"),
    "beem": ("BEEM", "#ee7fac"),
    "corrector": ("EEFP corrector", "#008a17"),
}


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=9, length=0)


def new_figure(width, height):
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(width, height), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    return fig


def line(ax, x, y, color, label):
    ax.plot(x, y, color=color, linewidth=2, label=label, solid_capstyle="round", zorder=3)
    ax.plot(x, y, linestyle="none", marker="o", markersize=5.5, markerfacecolor=color,
            markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)


def load_validation(path: Path, final_test: bool):
    outputs = load_exit_outputs(path)
    if outputs.metadata.get("split") != "val" and not final_test:
        raise SystemExit(f"{path} is not from the validation split; add --final-test only for the final evaluation")
    return outputs


def plot_exits(args):
    series = []
    for item in args.series:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit("--series must look like NAME=path/to/outputs.npz")
        outputs = load_validation(Path(path), args.final_test)
        series.append((name, outputs, exit_metrics(outputs.logits, outputs.labels)))
    if len(series) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} series")
    logistic = None
    if args.logistic:
        lr = load_validation(args.logistic, args.final_test)
        logistic = exit_metrics(lr.logits, lr.labels)

    fig = new_figure(9.2, 3.8)
    axes = fig.subplots(1, 2, sharey=True)
    values = [v for _, _, m in series for key in ("exit_macro_f1", "exit_accuracy") for v in m[key]]
    if logistic:
        values += logistic["exit_macro_f1"] + logistic["exit_accuracy"]
    low, high = min(values), max(values)
    pad = (high - low) * 0.08
    for ax, key, title in zip(axes, ("exit_macro_f1", "exit_accuracy"), ("Macro-F1 by exit", "Accuracy by exit")):
        style_axes(ax)
        for (name, outputs, metrics), color in zip(series, SERIES):
            exits = range(1, outputs.num_exits + 1)
            line(ax, list(exits), metrics[key], color, name)
            ax.annotate(name, (outputs.num_exits, metrics[key][-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK_2)
        if logistic:
            value = logistic[key][0]
            ax.axhline(value, color=MUTED, linewidth=1, zorder=2)
            ax.annotate(f"Logistic regression {value:.3f}", (10, value), xytext=(0, -4), textcoords="offset points",
                        ha="right", va="top", fontsize=8.5, color=MUTED)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
        ax.set_xlabel("Exit", fontsize=9, color=INK_2)
        ax.set_xticks(range(1, 11))
        ax.set_xlim(0.6, 11.6)
        ax.set_ylim(low - pad, high + pad)
    axes[0].set_ylabel("Validation score", fontsize=9, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(series), frameon=False, fontsize=9,
               labelcolor=INK_2, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out = args.out or Path("results/figures/exits_val.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["series", "exit", "compute_share", "macro_f1", "accuracy"])
        for name, outputs, metrics in series:
            shares = outputs.compute_profile().fractions(all_heads=False)
            for k in range(outputs.num_exits):
                writer.writerow([name, k + 1, f"{shares[k]:.4f}", f"{metrics['exit_macro_f1'][k]:.4f}",
                                 f"{metrics['exit_accuracy'][k]:.4f}"])
        if logistic:
            writer.writerow(["logistic regression", 1, "", f"{logistic['exit_macro_f1'][0]:.4f}",
                             f"{logistic['exit_accuracy'][0]:.4f}"])
    print("Saved:", out, "and", out.with_suffix(".csv"))


def plot_confidence(args):
    result = json.loads(args.baselines.read_text())
    if result["outputs_metadata"].get("split") != "val" and not args.final_test:
        raise SystemExit("these results are not from the validation split; add --final-test only for the final evaluation")
    fixed, sweep = result["fixed_exits"], result["confidence_sweep"]
    fig = new_figure(6.4, 4.2)
    ax = fig.subplots()
    style_axes(ax)
    for budget in BUDGETS:
        ax.axvline(100 * budget, color=AXIS, linewidth=0.8, zorder=1)
        ax.annotate(f"{budget:.0%} budget", (100 * budget, 0), xycoords=("data", "axes fraction"),
                    xytext=(3, 4), textcoords="offset points", va="bottom", fontsize=8, color=MUTED)
    line(ax, [100 * r["compute"] for r in fixed], [r["macro_f1"] for r in fixed], SERIES[0], "Fixed exit")
    for r in fixed:
        if r["exit"] in (1, 2, 4, 10):
            ax.annotate(f"exit {r['exit']}", (100 * r["compute"], r["macro_f1"]), xytext=(6, -10),
                        textcoords="offset points", fontsize=8, color=INK_2)
    ax.plot([100 * r["compute"] for r in sweep], [r["macro_f1"] for r in sweep], color=SERIES[1], linewidth=2,
            label="Confidence only (from exit 2)", zorder=3)
    if "logistic_regression" in result:
        lr = result["logistic_regression"]
        ax.plot([100 * lr["compute"]], [lr["macro_f1"]], marker="o", markersize=5.5, color=MUTED,
                markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none", zorder=4)
        ax.annotate(f"logistic regression {lr['macro_f1']:.3f}", (100 * lr["compute"], lr["macro_f1"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlim(0, 103)
    ax.set_xlabel("Compute (% of the full network's multiply-adds)", fontsize=9, color=INK_2)
    ax.set_ylabel("Validation macro-F1", fontsize=9, color=INK_2)
    ax.set_title("Macro-F1 against compute", loc="left", fontsize=11, color=INK, pad=8)
    legend = ax.legend(loc="center right", frameon=True, fontsize=9, labelcolor=INK_2,
                       facecolor=SURFACE, edgecolor="none", framealpha=1)
    legend.set_zorder(5)
    fig.tight_layout()

    out = args.out or args.baselines.with_name(args.baselines.stem + "_confidence.png")
    if args.out is None:
        out = Path("results/figures") / out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rule", "setting", "compute_share", "macro_f1", "accuracy"])
        for r in fixed:
            writer.writerow(["fixed exit", r["exit"], f"{r['compute']:.4f}", f"{r['macro_f1']:.4f}", f"{r['accuracy']:.4f}"])
        for r in sweep:
            writer.writerow(["confidence only", r["threshold"], f"{r['compute']:.4f}", f"{r['macro_f1']:.4f}",
                             f"{r['accuracy']:.4f}"])
    print("Saved:", out, "and", out.with_suffix(".csv"))


def rule_curves(per_seed: dict, grid):
    """Each rule's macro-F1 at every compute share in grid, per seed: {rule: array [seeds, grid]}.

    Points between settings are interpolated between grid neighbours, as tune.py does at the budgets.
    """
    import numpy as np
    from tune import operating_point
    curves = {}
    seeds = list(per_seed.values())
    for name in RULE_STYLE:
        if not all(name in seed for seed in seeds):
            continue
        # A rule tuned on other images (the corrector) also gets its baseline curve on those images.
        for key, field in ((name, "points"), (f"{name}:baseline", "baseline_points")):
            if field not in seeds[0][name]:
                continue
            rows = []
            for seed in seeds:
                row = [operating_point(seed[name][field], c) for c in grid]
                rows.append([pt["macro_f1"] if pt["reachable"] else np.nan for pt in row])
            curves[key] = np.array(rows)
    return curves


def difference(curves: dict, name: str):
    """A rule's per-seed difference from confidence only, on the images the rule was tuned on."""
    return curves[name] - curves.get(f"{name}:baseline", curves["confidence"])


def real_points(per_seed: dict, name: str):
    """Mean compute and macro-F1 over seeds of each setting of a rule (for rules with few settings)."""
    import numpy as np
    seeds = list(per_seed.values())
    count = len(seeds[0][name]["points"])
    return [(seeds[0][name]["points"][i]["setting"],
             float(np.mean([s[name]["points"][i]["compute"] for s in seeds])),
             float(np.mean([s[name]["points"][i]["macro_f1"] for s in seeds]))) for i in range(count)]


def plot_rules(args):
    import warnings
    with warnings.catch_warnings():
        # Compute shares a rule cannot reach are NaN; averaging an all-NaN column is expected there.
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        warnings.filterwarnings("ignore", "Degrees of freedom", RuntimeWarning)
        _plot_rules(args)


def _plot_rules(args):
    import numpy as np
    result = json.loads(args.tuning.read_text())
    if result.get("split") != "val" and not args.final_test:
        raise SystemExit("these results are not from the validation split; add --final-test only for the final evaluation")
    per_seed = result["per_seed"]
    grid = np.round(np.arange(0.25, 0.9901, 0.01), 4)  # fixed exit 10 alone stays just under 100%
    curves = rule_curves(per_seed, grid)
    split = "Validation" if result.get("split") == "val" else "Test"

    fig = new_figure(11, 4.4)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in (left, right):
        style_axes(ax)
        for budget in BUDGETS:
            ax.axvline(100 * budget, color=AXIS, linewidth=0.8, zorder=1)
            ax.annotate(f"{budget:.0%}", (100 * budget, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, -12), textcoords="offset points", fontsize=8, color=MUTED)
        ax.set_xlim(23, 102)
        ax.set_xlabel("Compute (% of the full network's multiply-adds)", fontsize=9, color=INK_2)

    x = 100 * grid
    styles = {name: style for name, style in RULE_STYLE.items() if name in curves}
    for name, (label, color) in styles.items():
        mean = np.nanmean(curves[name], 0)  # seed-to-seed SD (about 0.005) would hide the rules; see the right panel
        left.plot(x, mean, color=color, linewidth=2, label=label, solid_capstyle="round", zorder=3)
        if name in ("fixed", "patience"):  # few settings: mark the real (non-interpolated) points
            pts = [(c, f) for _, c, f in real_points(per_seed, name) if c >= 0.23]
            left.plot([100 * c for c, _ in pts], [f for _, f in pts], linestyle="none", marker="o", markersize=5,
                      markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
        if name != "confidence":
            diff = difference(curves, name)
            d_mean, d_sd = 100 * np.nanmean(diff, 0), 100 * np.nanstd(diff, 0, ddof=1)
            right.fill_between(x, d_mean - d_sd, d_mean + d_sd, color=color, alpha=0.12, linewidth=0, zorder=2)
            right.plot(x, d_mean, color=color, linewidth=2, solid_capstyle="round", zorder=3)
    right.axhline(0, color=RULE_STYLE["confidence"][1], linewidth=1.2, zorder=2)

    left.set_ylim(0.85, 0.92)
    left.set_ylabel(f"{split} macro-F1", fontsize=9, color=INK_2)
    left.set_title(f"Macro-F1 against compute (mean of {len(per_seed)} seeds)", loc="left",
                   fontsize=11, color=INK, pad=8)
    legend = left.legend(loc="lower right", frameon=True, fontsize=8.5, labelcolor=INK_2,
                         facecolor=SURFACE, edgecolor="none", framealpha=1)
    legend.set_zorder(5)
    top = max(100 * (np.nanmean(difference(curves, n), 0) + np.nanstd(difference(curves, n), 0, ddof=1)).max()
              for n in styles if n != "confidence")
    right.set_ylim(-3, max(0.6, np.ceil((top + 0.15) * 4) / 4))
    right.set_ylabel("Difference from confidence only (points of macro-F1)", fontsize=9, color=INK_2)
    right.set_title("Paired difference from confidence only (mean and SD)", loc="left", fontsize=11,
                    color=INK, pad=8)
    # Direct labels (identity is never color alone), placed where the curves separate.
    def diff_at(name, c):
        return float(np.interp(c, x, 100 * np.nanmean(difference(curves, name), 0)))
    right.annotate("Confidence + stability", (52, diff_at("stability", 52)), xytext=(0, 10),
                   textcoords="offset points", fontsize=8, color=INK_2)
    right.annotate("Confidence + agreement", (29, diff_at("agreement", 29)), xytext=(8, -6),
                   textcoords="offset points", fontsize=8, color=INK_2)
    right.annotate("Fixed exit", (36.6, diff_at("fixed", 36.6)), xytext=(-6, 0), textcoords="offset points",
                   ha="right", va="center", fontsize=8, color=INK_2)
    right.annotate("Patience", (42, diff_at("patience", 42)), xytext=(8, -4), textcoords="offset points",
                   fontsize=8, color=INK_2)
    right.annotate("BEEM", (33, diff_at("beem", 33)), xytext=(-6, -4), textcoords="offset points", ha="right",
                   fontsize=8, color=INK_2)
    if "corrector" in styles:
        right.annotate("EEFP corrector", (45, diff_at("corrector", 45)), xytext=(4, 8), textcoords="offset points",
                       fontsize=8, color=INK_2)
    right.annotate("Confidence only (zero)", (99, 0), xytext=(0, -12), textcoords="offset points", ha="right",
                   fontsize=8, color=INK_2)
    clipped = [styles[n][0].lower() for n in styles if n != "confidence"
               and np.nanmin(100 * np.nanmean(difference(curves, n), 0)) < -3]
    note = (f" In the right panel, {' and '.join(clipped)} fall below -3 points at the lowest compute."
            if clipped else "")
    fig.text(0.01, 0.01, f"{split} split. Lines interpolate between neighbouring settings; dots on fixed exit and "
             "patience are real settings. Confidence + stability includes confidence only, so on the tuning data "
             "it cannot fall below zero." + note + (
                 " The EEFP corrector is scored on the validation half its correctors did not train on, and its "
                 "difference is taken against confidence only on that same half." if "corrector" in styles else ""),
             fontsize=7.5, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out = args.out or Path("results/figures") / (args.tuning.stem + "_rules.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rule", "compute_share", "macro_f1_mean", "macro_f1_sd",
                         "diff_vs_confidence_mean", "diff_vs_confidence_sd"])
        for name, (label, _) in styles.items():
            diff = difference(curves, name)
            for i, c in enumerate(grid):
                writer.writerow([label, f"{c:.2f}", f"{np.nanmean(curves[name][:, i]):.4f}",
                                 f"{np.nanstd(curves[name][:, i], ddof=1):.4f}",
                                 f"{np.nanmean(diff[:, i]):.5f}", f"{np.nanstd(diff[:, i], ddof=1):.5f}"])
    print("Saved:", out, "and", out.with_suffix(".csv"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    exits = commands.add_parser("exits", help="Validation macro-F1 and accuracy at every exit")
    exits.add_argument("--series", action="append", required=True, help="NAME=outputs.npz (up to two)")
    exits.add_argument("--logistic", type=Path, help="Logistic-regression outputs, drawn as a reference line")
    exits.add_argument("--out", type=Path)
    exits.add_argument("--final-test", action="store_true")
    confidence = commands.add_parser("confidence", help="Macro-F1 against compute from sweep.py results")
    confidence.add_argument("baselines", type=Path, help="*_baselines.json from sweep.py")
    confidence.add_argument("--out", type=Path)
    confidence.add_argument("--final-test", action="store_true")
    rules = commands.add_parser("rules", help="Every rule against compute, from tune.py results")
    rules.add_argument("tuning", type=Path, help="tuning JSON from tune.py")
    rules.add_argument("--out", type=Path)
    rules.add_argument("--final-test", action="store_true")
    args = p.parse_args(argv)
    {"exits": plot_exits, "confidence": plot_confidence, "rules": plot_rules}[args.command](args)


if __name__ == "__main__":
    main()
