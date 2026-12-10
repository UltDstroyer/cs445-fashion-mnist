"""Time true sequential inference on the CPU, one image at a time (plan step 14).

For each frozen seed, rule and budget, the network runs on one image at a time
and stops as soon as the rule says so; later blocks are never run. Latency is
reported separately from multiply-adds, because real time also includes the
rule's own Python and numpy work and the overhead of each step.

Each budget's operating point mixes two settings with weight w (see tune.py), so
both settings are timed and their latencies are mixed with the same w. A fixed
exit runs the stem, its blocks and its own head only. Two references are timed
too: the full model (every block and head in one forward pass), fixed exit 10
(blocks only, one head) and sequential inference that never stops early (the
same step-by-step loop as the rules, checking every head, with no rule work).

Protocol: the same random sample of test images for every seed (the test split
was already scored once in step 13; nothing here is scored or tuned), one CPU
thread, a warm-up pass, then --repeats timed passes. Every pass runs the settings
in a new random order so slow drift is spread across rules. Spread is the SD
across passes.

Exit check: the exits from sequential inference are compared with the frozen
rule applied to (a) logits from a CPU forward pass of the same images, which must
match exactly, and (b) the saved step-13 test logits (made on the Mac GPU), where
rare differences can come from tiny numerical differences between devices.

    python latency.py
writes results/latency.json (never overwritten).
"""

import argparse
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

import corrector
from data import get_image_splits
from exit_outputs import load_exit_outputs, softmax
from final import verify_manifest
from freeze import FROZEN
from model import build_model
from rules import beem_scores, unchanged_transitions
from tune import RULES_BY_NAME

SAMPLE_SEED = 0


def make_stop(name: str, setting: dict):
    """should_stop(exit_number, logits_so_far) for one frozen rule setting.

    Each decision uses only exits up to the current one, exactly as the rules in
    rules.py do on saved outputs.
    """
    if name in ("confidence", "agreement", "stability"):
        q = setting["threshold"]
        d = setting.get("max_change")

        def stop(m, history):
            p = softmax(history.numpy())
            ok = p[:, -1].max(axis=-1) >= q
            if name == "agreement":
                ok &= p[:, -1].argmax(axis=-1) == p[:, -2].argmax(axis=-1)
            if name == "stability":
                ok &= np.abs(p[:, -1] - p[:, -2]).max(axis=-1) <= d
            return torch.from_numpy(ok)
    elif name == "patience":
        k = setting["patience"]

        def stop(m, history):
            return torch.from_numpy(unchanged_transitions(softmax(history.numpy()))[:, -1] >= k)
    elif name == "beem":
        weights, alpha = np.asarray(setting["weights"]), setting["alpha"]

        def stop(m, history):
            return torch.from_numpy(beem_scores(softmax(history.numpy()), weights[:m])[:, -1] >= alpha)
    elif name == "corrector":
        weights, _ = corrector.load_correctors(setting["correctors"])
        q = setting["threshold"]

        def stop(m, history):
            w = weights[m]
            features = corrector.history_features(softmax(history.numpy()), m).astype(np.float64)
            logit = np.maximum(features @ w["w1"].T + w["b1"], 0) @ w["w2"].T[:, 0] + w["b2"][0]
            return torch.from_numpy(1 / (1 + np.exp(-logit)) >= q)
    else:
        raise ValueError(f"no sequential stop for rule {name!r}")
    return stop


@torch.inference_mode()
def fixed_forward(model, x, exit_number: int) -> torch.Tensor:
    """Stem, blocks 1..k and head k only."""
    h = model._stem(x)
    for block in model.blocks[:exit_number]:
        h = block(h)
    return model.heads[exit_number - 1](h)


def runner(model, name: str, setting: dict):
    """A function image -> exit number that runs one image the way the rule would."""
    if name == "fixed":
        k = setting["exit"]
        return lambda x: (fixed_forward(model, x, k), k)[1]
    if name == "full":
        return lambda x: (model(x), model.num_exits)[1]
    if name == "never":
        def never(x):
            with torch.inference_mode():
                return int(model.predict_sequential(
                    x, lambda m, h: torch.zeros(len(h), dtype=torch.bool), min_exit=2)[1][0])
        return never
    stop = make_stop(name, setting)

    def run(x):
        with torch.inference_mode():
            return int(model.predict_sequential(x, stop, min_exit=2)[1][0])
    return run


def time_pass(run, images) -> tuple[float, np.ndarray]:
    """Mean seconds per image over one pass, and the exit each image used."""
    exits = np.empty(len(images), dtype=np.int64)
    gc.disable()
    try:
        start = time.perf_counter()
        for i, x in enumerate(images):
            exits[i] = run(x)
        elapsed = time.perf_counter() - start
    finally:
        gc.enable()
    return elapsed / len(images), exits


def settings_for_seed(frozen_settings: dict, seed: str) -> dict:
    """Unique settings to time: {key: (rule, setting)}, keyed by rule and setting."""
    unique = {"full": ("full", {}), "fixed:10": ("fixed", {"exit": 10}), "never": ("never", {})}
    for name, rule in frozen_settings["per_seed"][seed].items():
        for point in rule["budgets"].values():
            for side in ("lower", "upper"):
                setting = point[side]["setting"]
                unique[f"{name}:{json.dumps(setting, sort_keys=True)}"] = (name, setting)
    return unique


def measure_seed(model, images, unique: dict, repeats: int, rng) -> dict:
    """Seconds per image for each setting and pass, and the exits used (identical across passes)."""
    runs = {key: runner(model, name, setting) for key, (name, setting) in unique.items()}
    for run in runs.values():  # warm-up
        time_pass(run, images[:50])
    seconds = {key: [] for key in runs}
    exits = {}
    for _ in range(repeats):
        for key in rng.permutation(list(runs)):
            mean, used = time_pass(runs[key], images)
            seconds[key].append(mean)
            if key in exits and not np.array_equal(exits[key], used):
                raise RuntimeError(f"{key}: exits changed between passes")
            exits[key] = used
    return {"seconds": seconds, "exits": exits}


def exit_check(name: str, setting: dict, used: np.ndarray, cpu_logits: np.ndarray, saved_logits: np.ndarray) -> dict:
    rule = RULES_BY_NAME[name]
    expected_cpu = rule.exits(softmax(cpu_logits), setting)
    expected_saved = rule.exits(softmax(saved_logits), setting)
    return {"match_cpu_logits": int((used == expected_cpu).sum()),
            "match_saved_test_logits": int((used == expected_saved).sum()), "images": int(len(used))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3", "4"])
    p.add_argument("--images", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--frozen", type=Path, default=FROZEN)
    p.add_argument("--out", type=Path, default=Path("results/latency.json"))
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"{args.out} already exists; choose another --out")
    if args.images < 50 or args.repeats < 2 or args.threads < 1:
        p.error("need at least 50 images, 2 repeats and 1 thread")
    verify_manifest(args.frozen)
    settings = json.loads((args.frozen / "settings.json").read_text())
    torch.set_num_threads(args.threads)

    result = {"protocol": {"device": "cpu", "threads": args.threads, "batch_size": 1, "images": args.images,
                           "repeats": args.repeats, "sample_seed": SAMPLE_SEED, "split": "test",
                           "machine": platform.machine(), "processor": platform.processor(),
                           "torch": torch.__version__, "python": platform.python_version()},
              "per_seed": {}}
    sample = None
    for seed in args.seeds:
        checkpoint = torch.load(args.frozen / f"checkpoints/cnn_final_seed{seed}.pt", map_location="cpu",
                                weights_only=True)
        model = build_model(checkpoint["model_config"]).eval()
        model.load_state_dict(checkpoint["model_state"])
        if sample is None:
            config = checkpoint["data_config"]
            splits = get_image_splits(Path(config["data_dir"]), config["demo"], config["val_size"],
                                      config["split_seed"], download=False)
            sample = np.sort(np.random.default_rng(SAMPLE_SEED).choice(len(splits.test_y), args.images,
                                                                        replace=False))
            images = [torch.as_tensor(splits.test_x[i:i + 1], dtype=torch.float32) for i in sample]
        saved = load_exit_outputs(Path(f"results/cnn_final_seed{seed}_test_outputs.npz"))
        if not np.array_equal(saved.image_indices[sample], sample):
            raise RuntimeError("saved test outputs are not in test-image order")
        with torch.inference_mode():
            cpu_logits = np.stack([model(x)[0].numpy() for x in images])

        unique = settings_for_seed(settings, seed)
        measured = measure_seed(model, images, unique, args.repeats, np.random.default_rng(int(seed)))
        per_key = {}
        for key, (name, setting) in unique.items():
            row = {"rule": name, "setting": setting, "ms_per_image": [1e3 * s for s in measured["seconds"][key]],
                   "mean_exit": float(measured["exits"][key].mean())}
            if name not in ("full", "never"):
                row["exit_check"] = exit_check(name, setting, measured["exits"][key], cpu_logits,
                                               saved.logits[sample])
            per_key[key] = row
        budgets = {}
        for name, rule in settings["per_seed"][seed].items():
            budgets[name] = {}
            for b, point in rule["budgets"].items():
                lo, hi = (per_key[f"{name}:{json.dumps(point[s]['setting'], sort_keys=True)}"]
                          for s in ("lower", "upper"))
                w = point["weight"]
                per_pass = [(1 - w) * a + w * c for a, c in zip(lo["ms_per_image"], hi["ms_per_image"])]
                budgets[name][b] = {"weight": w, "ms_per_image": per_pass}
        result["per_seed"][seed] = {"settings": per_key, "budgets": budgets}
        full = np.mean(per_key["full"]["ms_per_image"])
        print(f"seed {seed}: full model {full:.3f} ms/image")

    result["summary"] = summarize(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_summary(result, settings)
    print("Saved:", args.out)


def summarize(result: dict) -> dict:
    """Per rule and budget: mean ms/image across seeds, SD across seeds, mean SD across passes, share of exit 10."""
    seeds = result["per_seed"]
    first = next(iter(seeds.values()))

    def stats(per_seed_passes):
        means = np.array([np.mean(p) for p in per_seed_passes])
        return {"ms_mean": float(means.mean()), "ms_sd_across_seeds": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
                "ms_sd_across_passes": float(np.mean([np.std(p, ddof=1) for p in per_seed_passes])),
                "ms_min_pass": float(min(min(p) for p in per_seed_passes)),
                "ms_max_pass": float(max(max(p) for p in per_seed_passes)),
                "share_of_fixed_exit_10": float(np.mean(means / reference("fixed:10"))),
                "share_of_never_stop": float(np.mean(means / reference("never")))}

    def reference(key):
        return np.array([np.mean(s["settings"][key]["ms_per_image"]) for s in seeds.values()])

    def passes(key):
        return [s["settings"][key]["ms_per_image"] for s in seeds.values()]

    summary = {"full_model": stats(passes("full")), "fixed_exit_10": stats(passes("fixed:10")),
               "never_stop": stats(passes("never")), "rules": {}}
    for name, by_budget in first["budgets"].items():
        summary["rules"][name] = {b: stats([s["budgets"][name][b]["ms_per_image"] for s in seeds.values()])
                                  for b in by_budget}
    checks = [row["exit_check"] for s in seeds.values() for row in s["settings"].values() if "exit_check" in row]
    summary["exit_check"] = {"timed_runs": len(checks), "images_checked": sum(c["images"] for c in checks),
                             "mismatch_cpu_logits": sum(c["images"] - c["match_cpu_logits"] for c in checks),
                             "mismatch_saved_test_logits": sum(c["images"] - c["match_saved_test_logits"]
                                                               for c in checks)}
    return summary


def print_summary(result: dict, settings: dict) -> None:
    s = result["summary"]
    print(f"\nCPU, {result['protocol']['threads']} thread, one image at a time. "
          "ms per image: mean over seeds (SD across seeds; mean SD across passes); "
          "share of fixed exit 10 / of never-stop sequential")
    for label, key in (("Full model (all heads)", "full_model"), ("Fixed exit 10", "fixed_exit_10"),
                       ("Never stop (sequential)", "never_stop")):
        r = s[key]
        print(f"  {label:24s} {r['ms_mean']:.3f} ({r['ms_sd_across_seeds']:.3f}; {r['ms_sd_across_passes']:.3f})")
    for b in map(str, settings["budgets"]):
        print(f"\nBudget {float(b):.0%}")
        for name, label in settings["rules"].items():
            r = s["rules"][name][b]
            print(f"  {label:24s} {r['ms_mean']:.3f} ({r['ms_sd_across_seeds']:.3f}; {r['ms_sd_across_passes']:.3f})"
                  f"  {r['share_of_fixed_exit_10']:.0%} / {r['share_of_never_stop']:.0%}")
    c = s["exit_check"]
    print(f"\nExit check: {c['images_checked']} image runs; mismatches vs CPU logits {c['mismatch_cpu_logits']}, "
          f"vs saved test logits {c['mismatch_saved_test_logits']}")


if __name__ == "__main__":
    main()
