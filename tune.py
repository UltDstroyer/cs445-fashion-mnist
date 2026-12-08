"""Tune every stopping rule on validation outputs and record its settings at each compute budget (step 11).

For each seed's saved validation outputs, every rule is run at every setting in
its grid, giving a curve of (compute, macro-F1) points. A budget such as 60% of
the full model rarely falls exactly on a point, so at each budget the rule is
represented by two neighbouring settings in its grid, one at or below the
budget and one at or above it, and a weight w: using the upper setting on a
share w of the images and the lower on the rest averages exactly to the budget.
Compute and accuracy of such a mixture are exactly the weighted averages;
macro-F1 is reported the same way (an approximation, since macro-F1 is not
linear in the images). If a setting lands exactly on the budget it is used
alone. A budget outside the range a rule can reach is marked unreachable.

Each rule's grid is one or more curves along which compute never decreases (a
higher threshold, patience or exit never stops earlier), so the neighbours that
bracket a budget are well defined. Confidence + stability has one curve per
max_change, each running over the thresholds; the curve with the highest
macro-F1 at the budget is kept. Its max_change = 1 curve is confidence only.

BEEM's exit weights are each exit's accuracy on the tuning outputs (BEEM-A in
Bajpai & Hanawal). They are stored in every BEEM setting, so applying recorded
settings to test reuses the validation weights instead of recomputing them.

The EEFP confidence corrector (Kubaty et al., see corrector.py) is included when
--correctors names the folder of trained correctors. It is tuned only on the
validation half its correctors did not train on (half B), its compute includes
the correctors it runs, and its paired difference is taken against confidence
only tuned on that same half. Its settings name the corrector file, which test
evaluation reuses.

Writes results/tuning_val.json: every point of every curve and the recorded
settings per seed, rule and budget. apply_recorded() applies recorded settings to
other outputs (the test outputs in step 13) without retuning. Outputs from the
test split are refused: tuning uses validation only.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from exit_outputs import load_exit_outputs
import corrector
from rules import (beem_exits, confidence_agreement_exits, confidence_exits, confidence_stability_exits,
                   first_stop, fixed_exit, patience_exits, score)

BUDGETS = (0.4, 0.6, 0.8)
PRIMARY_BUDGET = 0.6
TIE = 1e-9  # macro-F1 differences smaller than this are rounding noise, treated as zero

# Shared by every confidence-based rule: steps of 0.01, then ever closer to 1
# (the exits are overconfident, so the high-compute settings sit above 0.99).
THRESHOLDS = tuple(sorted(set(
    [round(q, 2) for q in np.arange(0.10, 0.955, 0.01)]
    + [round(1 - 10 ** -k, 10) for k in np.arange(1.4, 7.01, 0.1)]
)))
MAX_CHANGES = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
PATIENCES = tuple(range(1, 10))
# BEEM's score is a sum of up to 10 terms of (accuracy x confidence), each at most 1.
ALPHAS = tuple(round(a, 3) for a in np.arange(0.02, 10.001, 0.02))


def exit_accuracies(outputs) -> list[float]:
    """Each exit's accuracy on these outputs: BEEM's exit weights."""
    return [float(a) for a in (outputs.logits.argmax(axis=-1) == outputs.labels[:, None]).mean(axis=0)]


@dataclass(frozen=True)
class Rule:
    name: str
    label: str
    curves: Callable[..., list[list[dict]]]        # tuning outputs -> settings, as curves of rising compute
    exits: Callable[[np.ndarray, dict], np.ndarray]  # probabilities, setting -> exit per image
    all_heads: bool = True                         # adaptive rules pay for every head they check
    extra: Callable[[dict], list] | None = None    # setting -> extra multiply-adds at each exit checked


def _corrector_exits(probabilities: np.ndarray, setting: dict) -> np.ndarray:
    weights, _ = corrector.load_correctors(setting["correctors"])
    return first_stop(corrector.corrector_scores(probabilities, weights) >= setting["threshold"])


RULES = (
    Rule("fixed", "Fixed exit", lambda o, **_: [[{"exit": k} for k in range(1, o.num_exits + 1)]],
         lambda p, s: fixed_exit(len(p), s["exit"]), all_heads=False),
    Rule("confidence", "Confidence only", lambda o, **_: [[{"threshold": q} for q in THRESHOLDS]],
         lambda p, s: confidence_exits(p, s["threshold"])),
    Rule("patience", "Patience", lambda o, **_: [[{"patience": k} for k in PATIENCES if k < o.num_exits]],
         lambda p, s: patience_exits(p, s["patience"])),
    Rule("agreement", "Confidence + agreement", lambda o, **_: [[{"threshold": q} for q in THRESHOLDS]],
         lambda p, s: confidence_agreement_exits(p, s["threshold"])),
    Rule("stability", "Confidence + stability",
         lambda o, **_: [[{"threshold": q, "max_change": d} for q in THRESHOLDS] for d in MAX_CHANGES],
         lambda p, s: confidence_stability_exits(p, s["threshold"], s["max_change"])),
    Rule("beem", "BEEM", lambda o, **_: [[{"alpha": a, "weights": w} for a in ALPHAS] for w in [exit_accuracies(o)]],
         lambda p, s: beem_exits(p, s["weights"], s["alpha"])),
    Rule("corrector", "EEFP corrector",
         lambda o, correctors=None, **_: [[{"threshold": q, "correctors": str(correctors)} for q in THRESHOLDS]],
         _corrector_exits, extra=lambda s: corrector.load_correctors(s["correctors"])[1]["multiply_adds"]),
)
RULES_BY_NAME = {rule.name: rule for rule in RULES}


def _score_setting(outputs, rule: Rule, setting: dict, probabilities: np.ndarray) -> dict:
    return score(outputs, rule.exits(probabilities, setting), probabilities, all_heads=rule.all_heads,
                 extra_multiply_adds=rule.extra(setting) if rule.extra else None)


def sweep_rule(outputs, rule: Rule, probabilities: np.ndarray | None = None, **context) -> list[dict]:
    """Every setting of one rule, curve by curve, with its compute, macro-F1, accuracy and exit counts."""
    probabilities = outputs.probabilities() if probabilities is None else probabilities
    return [{"curve": curve, "setting": setting, **_score_setting(outputs, rule, setting, probabilities)}
            for curve, settings in enumerate(rule.curves(outputs, **context)) for setting in settings]


def operating_point(points: list[dict], budget: float, metric: str = "macro_f1") -> dict:
    """Two neighbouring settings on one curve, mixed so their average compute equals the budget.

    Points carry a "curve" number (default 0) and are in grid order within each
    curve, with compute never decreasing. With several curves, the one with the
    highest interpolated metric at the budget is kept (ties: the first).
    """
    compute = np.array([p["compute"] for p in points])
    if not compute.min() <= budget <= compute.max():
        return {"reachable": False, "budget": budget,
                "compute_range": [float(compute.min()), float(compute.max())]}
    best = None
    for curve in dict.fromkeys(p.get("curve", 0) for p in points):
        members = [p for p in points if p.get("curve", 0) == curve]
        c = np.array([p["compute"] for p in members])
        if np.any(np.diff(c) < -1e-12):
            raise ValueError("compute must not decrease along a curve")
        for i in range(len(members)):
            j = min(i + 1, len(members) - 1)
            if c[i] == budget:
                lo, hi, w = members[i], members[i], 0.0
            elif c[i] < budget < c[j]:
                lo, hi, w = members[i], members[j], float((budget - c[i]) / (c[j] - c[i]))
            else:
                continue
            value = (1 - w) * lo[metric] + w * hi[metric]
            if best is None or value > best[0]:
                best = (value, lo, hi, w)
            break  # the first bracket on a curve: later ones can only repeat a tie at the budget
    if best is None:  # the budget lies between curves but on none of them
        return {"reachable": False, "budget": budget,
                "compute_range": [float(compute.min()), float(compute.max())]}
    _, lo, hi, w = best
    return {"reachable": True, "budget": budget, "weight": w,
            "lower": _brief(lo), "upper": _brief(hi), **_mix(lo, hi, w)}


def _brief(point: dict) -> dict:
    return {k: point[k] for k in ("setting", "compute", "macro_f1", "accuracy")}


def _mix(lo: dict, hi: dict, w: float) -> dict:
    return {k: (1 - w) * lo[k] + w * hi[k] for k in ("compute", "macro_f1", "accuracy")}


def tune(outputs, budgets=BUDGETS, correctors: Path | None = None) -> dict:
    """Curves and recorded settings for every rule on one seed's validation outputs.

    With a corrector file, the corrector rule is tuned on the validation half its
    correctors did not train on, together with confidence only on that half as
    its paired baseline. Without one, the corrector rule is left out.
    """
    probabilities = outputs.probabilities()
    result = {}
    for rule in RULES:
        if rule.name == "corrector":
            if correctors is None:
                continue
            half = corrector.tuning_half(outputs, corrector.load_correctors(str(correctors))[1])
            half_probabilities = half.probabilities()
            points = sweep_rule(half, rule, half_probabilities, correctors=correctors)
            baseline = sweep_rule(half, RULES_BY_NAME["confidence"], half_probabilities)
            result[rule.name] = {
                "images": len(half.labels), "points": points,
                "budgets": {str(b): operating_point(points, b) for b in budgets},
                "baseline_points": baseline,
                "baseline_budgets": {str(b): operating_point(baseline, b) for b in budgets}}
            continue
        points = sweep_rule(outputs, rule, probabilities)
        result[rule.name] = {"images": len(outputs.labels), "points": points,
                             "budgets": {str(b): operating_point(points, b) for b in budgets}}
    return result


def apply_recorded(outputs, recorded: dict) -> dict:
    """Apply recorded settings ({rule: {budget: operating point}}) to other outputs without retuning."""
    probabilities = outputs.probabilities()
    applied = {}
    for name, by_budget in recorded.items():
        rule = RULES_BY_NAME[name]
        applied[name] = {}
        for budget, point in by_budget.items():
            if not point["reachable"]:
                applied[name][budget] = point
                continue
            lo, hi = ({"setting": point[side]["setting"],
                       **_score_setting(outputs, rule, point[side]["setting"], probabilities)}
                      for side in ("lower", "upper"))
            applied[name][budget] = {"reachable": True, "budget": point["budget"], "weight": point["weight"],
                                     "lower": _brief(lo), "upper": _brief(hi), **_mix(lo, hi, point["weight"])}
    return applied


def summarize(per_seed: dict, budgets=BUDGETS, baseline: str = "confidence") -> dict:
    """Mean and SD across seeds of each rule's macro-F1, and its paired difference from the baseline."""
    summary = {}
    names = [name for name in RULES_BY_NAME if all(name in seed for seed in per_seed.values())]
    for name in names:
        summary[name] = {}
        for b in map(str, budgets):
            points = [seed[name]["budgets"][b] for seed in per_seed.values()]
            if not all(p["reachable"] for p in points):
                summary[name][b] = {"reachable_seeds": sum(p["reachable"] for p in points)}
                continue
            f1 = np.array([p["macro_f1"] for p in points])
            # A rule tuned on other images (the corrector) carries its own baseline on those images.
            base = np.array([seed[name].get("baseline_budgets", seed[baseline]["budgets"])[b]["macro_f1"]
                             for seed in per_seed.values()])
            diff = np.where(np.abs(f1 - base) < TIE, 0.0, f1 - base)
            summary[name][b] = {
                "macro_f1_mean": float(f1.mean()), "macro_f1_sd": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
                "accuracy_mean": float(np.mean([p["accuracy"] for p in points])),
                "diff_vs_confidence_mean": float(diff.mean()),
                "diff_vs_confidence_sd": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
            }
            # The plan's definition of "helps" (section 1.3): mean paired difference positive and larger than its SD.
            summary[name][b]["helps"] = bool(name != baseline and diff.mean() > 0
                                             and diff.mean() > summary[name][b]["diff_vs_confidence_sd"])
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outputs", type=Path, nargs="+", help="Validation outputs from evaluate.py, one per seed (.npz)")
    p.add_argument("--budgets", type=float, nargs="+", default=list(BUDGETS))
    p.add_argument("--out", type=Path, default=Path("results/tuning_val.json"))
    p.add_argument("--correctors", type=Path,
                   help="Folder of trained correctors from corrector.py; adds the EEFP corrector rule")
    args = p.parse_args(argv)

    per_seed = {}
    for path in args.outputs:
        outputs = load_exit_outputs(path)
        if outputs.metadata.get("split") != "val":
            p.error(f"{path} is not from the validation split; tuning uses validation only")
        seed = (outputs.metadata.get("training_config") or {}).get("seed", path.stem)
        correctors = corrector.correctors_path_for(path, args.correctors) if args.correctors else None
        if correctors is not None and not correctors.exists():
            p.error(f"no correctors for {path} at {correctors}; run corrector.py first")
        per_seed[str(seed) if str(seed) not in per_seed else path.stem] = tune(outputs, args.budgets, correctors)
    summary = summarize(per_seed, args.budgets)
    result = {
        "split": "val", "outputs": [str(path) for path in args.outputs], "budgets": args.budgets,
        "primary_budget": PRIMARY_BUDGET, "selection_metric": "macro_f1",
        "grids": {"thresholds": THRESHOLDS, "max_changes": MAX_CHANGES, "patiences": PATIENCES, "alphas": ALPHAS},
        "rules": {rule.name: rule.label for rule in RULES if rule.name in summary},
        "per_seed": per_seed, "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    print(f"Validation only, {len(per_seed)} seeds. Macro-F1 mean (SD); paired difference from confidence only.")
    for b in map(str, args.budgets):
        print(f"\nBudget {float(b):.0%}{' (primary)' if float(b) == PRIMARY_BUDGET else ''}")
        for name, rule_label in result["rules"].items():
            row = summary[name][b]
            if "macro_f1_mean" not in row:
                print(f"  {rule_label:24s} unreachable on {len(per_seed) - row['reachable_seeds']} seeds")
                continue
            diff = "" if name == "confidence" else (
                f"   diff {row['diff_vs_confidence_mean']:+.4f} ({row['diff_vs_confidence_sd']:.4f})"
                f"{'  helps' if row['helps'] else ''}")
            print(f"  {rule_label:24s} {row['macro_f1_mean']:.4f} ({row['macro_f1_sd']:.4f}){diff}")
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
