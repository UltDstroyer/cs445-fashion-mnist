"""Freeze everything that affects the final results (plan step 12).

Copies into frozen/ (tracked by git):
    settings.json        the recorded settings of every rule, seed and budget from
                         results/tuning_val.json (no curves), the budgets, the
                         definition of "helps" and the validation summary
    correctors/          the trained confidence correctors, one file per seed
    checkpoints/         the five trained networks the test evaluation must use
    MANIFEST.json        SHA-256 of every frozen file and of the validation
                         outputs, the git commit the freeze was built from, and
                         package versions

final.py checks the manifest before scoring the test images. freeze.py refuses
to overwrite an existing freeze.

    python freeze.py
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np

FROZEN = Path("frozen")
HELPS = ("A rule helps at a budget if its mean per-seed macro-F1 difference from confidence only is "
         "positive and larger than the standard deviation of those differences (plan section 1.3). "
         "Differences smaller than 1e-9 count as zero. The primary budget is 60%; 40% and 80% are secondary.")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        return commit + (" (with uncommitted changes)" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def frozen_settings(tuning: dict, frozen_dir: Path) -> dict:
    """Recorded settings only, with corrector files pointing at their frozen copies."""
    per_seed = {}
    for seed, rules in tuning["per_seed"].items():
        per_seed[seed] = {}
        for name, rule in rules.items():
            budgets = json.loads(json.dumps(rule["budgets"]))
            for point in budgets.values():
                for side in ("lower", "upper"):
                    setting = point.get(side, {}).get("setting", {})
                    if "correctors" in setting:
                        setting["correctors"] = str(frozen_dir / "correctors" / Path(setting["correctors"]).name)
            per_seed[seed][name] = {"tuned_on_images": rule.get("images"), "budgets": budgets}
    return {
        "budgets": tuning["budgets"], "primary_budget": tuning["primary_budget"],
        "selection_metric": tuning["selection_metric"], "baseline": "confidence", "helps": HELPS,
        "rules": tuning["rules"], "grids": tuning["grids"], "validation_outputs": tuning["outputs"],
        "per_seed": per_seed, "validation_summary": tuning["summary"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tuning", type=Path, default=Path("results/tuning_val.json"))
    p.add_argument("--checkpoints", type=Path, nargs="+",
                   default=[Path(f"checkpoints/cnn_final_seed{s}.pt") for s in range(5)])
    p.add_argument("--out", type=Path, default=FROZEN)
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"{args.out} already exists; a freeze is never overwritten")
    commit = git_commit()  # before writing anything, so the freeze's own files don't count as changes

    tuning = json.loads(args.tuning.read_text())
    if tuning.get("split") != "val":
        p.error("the tuning results must come from the validation split")
    correctors = sorted({Path(pt[side]["setting"]["correctors"])
                         for rules in tuning["per_seed"].values() for pt in rules.get("corrector", {}).get(
                             "budgets", {}).values() if pt["reachable"] for side in ("lower", "upper")})
    for path in [*correctors, *args.checkpoints, *map(Path, tuning["outputs"])]:
        if not path.exists():
            p.error(f"missing {path}")

    (args.out / "correctors").mkdir(parents=True)
    (args.out / "checkpoints").mkdir()
    for path in correctors:
        shutil.copy2(path, args.out / "correctors" / path.name)
    for path in args.checkpoints:
        shutil.copy2(path, args.out / "checkpoints" / path.name)
    (args.out / "settings.json").write_text(json.dumps(frozen_settings(tuning, args.out), indent=1), encoding="utf-8")

    import torch
    files = sorted(f for f in args.out.rglob("*") if f.is_file())
    manifest = {
        "built_from_commit": commit,
        "files": {str(f): sha256(f) for f in files},
        "validation_outputs": {path: sha256(Path(path)) for path in tuning["outputs"]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Froze {len(files)} files into {args.out}/ (from commit {manifest['built_from_commit']})")


if __name__ == "__main__":
    main()
