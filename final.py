"""The one-time test evaluation (plan step 13). Applies the frozen settings to test outputs; never retunes.

First save each frozen network's test outputs (once; evaluate.py never overwrites them):
    python evaluate.py --checkpoint frozen/checkpoints/cnn_final_seed0.pt --split test --confirm-final-test
    ... and the same for seeds 1-4, then
    python final.py results/cnn_final_seed*_test_outputs.npz --confirm-final-test

Checks every frozen file against frozen/MANIFEST.json and that each test output
came from a frozen checkpoint, then applies every rule's recorded settings
(the two neighbouring settings and their weight; BEEM's validation weights;
the frozen correctors) to all test images. Reports, per rule and budget, the mean
and SD of macro-F1 over seeds, the compute reached on test, the paired
difference from confidence only, whether the rule "helps" under the frozen
definition, and the gap from validation. Writes results/final_test.json, which is
never overwritten.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from exit_outputs import load_exit_outputs
from freeze import FROZEN, sha256
from tune import apply_recorded, summarize


def verify_manifest(frozen: Path = FROZEN) -> dict:
    manifest = json.loads((frozen / "MANIFEST.json").read_text())
    for path, digest in manifest["files"].items():
        if not Path(path).exists() or sha256(Path(path)) != digest:
            raise SystemExit(f"{path} does not match the freeze; the frozen files must not change")
    return manifest


def evaluate_frozen(settings: dict, test_by_seed: dict) -> dict:
    """Apply the frozen settings to each seed's test outputs and summarize."""
    per_seed = {}
    for seed, outputs in test_by_seed.items():
        recorded = {name: rule["budgets"] for name, rule in settings["per_seed"][seed].items()}
        applied = apply_recorded(outputs, recorded)
        per_seed[seed] = {name: {"budgets": by_budget} for name, by_budget in applied.items()}
    budgets = settings["budgets"]
    summary = summarize(per_seed, budgets)  # every rule against confidence only on the same test images
    for name, by_budget in summary.items():
        for b in map(str, budgets):
            points = [per_seed[s][name]["budgets"][b] for s in per_seed]
            if not all(p["reachable"] for p in points):
                continue
            val = [settings["per_seed"][s][name]["budgets"][b]["macro_f1"] for s in per_seed]
            by_budget[b]["compute_mean"] = float(np.mean([p["compute"] for p in points]))
            by_budget[b]["val_to_test_gap_mean"] = float(np.mean([p["macro_f1"] for p in points]) - np.mean(val))
    return {"per_seed": per_seed, "summary": summary}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outputs", type=Path, nargs="+", help="Test outputs from evaluate.py, one per frozen seed")
    p.add_argument("--confirm-final-test", action="store_true", help="Required: this is the one-time test evaluation")
    p.add_argument("--frozen", type=Path, default=FROZEN)
    p.add_argument("--out", type=Path, default=Path("results/final_test.json"))
    args = p.parse_args(argv)
    if not args.confirm_final_test:
        p.error("this is the one-time test evaluation; add --confirm-final-test only when running it")
    if args.out.exists():
        p.error(f"{args.out} already exists; the final evaluation is not rerun")
    manifest = verify_manifest(args.frozen)
    settings = json.loads((args.frozen / "settings.json").read_text())
    frozen_checkpoints = {Path(f).resolve() for f in manifest["files"] if f.endswith(".pt")}

    test_by_seed = {}
    for path in args.outputs:
        outputs = load_exit_outputs(path)
        if outputs.metadata.get("split") != "test":
            p.error(f"{path} is not from the test split")
        if Path(outputs.metadata.get("checkpoint", "")).resolve() not in frozen_checkpoints:
            p.error(f"{path} was not made from a frozen checkpoint")
        test_by_seed[str(outputs.metadata["training_config"]["seed"])] = outputs
    if set(test_by_seed) != set(settings["per_seed"]):
        p.error(f"need test outputs for seeds {sorted(settings['per_seed'])}, got {sorted(test_by_seed)}")

    result = {"split": "test", "frozen_commit": manifest["built_from_commit"], "budgets": settings["budgets"],
              "primary_budget": settings["primary_budget"], "helps": settings["helps"],
              "outputs": [str(path) for path in args.outputs], **evaluate_frozen(settings, test_by_seed)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    print(f"TEST split, {len(test_by_seed)} seeds. Macro-F1 mean (SD); compute reached; difference from confidence only.")
    for b in map(str, settings["budgets"]):
        print(f"\nBudget {float(b):.0%}{' (primary)' if float(b) == settings['primary_budget'] else ''}")
        for name, label in settings["rules"].items():
            row = result["summary"][name][b]
            if "macro_f1_mean" not in row:
                print(f"  {label:24s} unreachable")
                continue
            diff = "" if name == "confidence" else (
                f"   diff {row['diff_vs_confidence_mean']:+.4f} ({row['diff_vs_confidence_sd']:.4f})"
                f"{'  helps' if row['helps'] else ''}")
            print(f"  {label:24s} {row['macro_f1_mean']:.4f} ({row['macro_f1_sd']:.4f})  "
                  f"compute {row['compute_mean']:.3f}{diff}")
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
