"""Choose a CNN's exit once, from early features, rather than checking every exit.

    python router.py train --checkpoints frozen/checkpoints/cnn_final_seed0.pt
    python router.py predict --router experiments/exit_router/seed0/router.pt --images images.npy

The frozen backbone is never updated. The official validation partition is split
50/25/25, stratified: router fitting / budget tuning / reporting. Test images are
never scored by this experiment. Report metrics are validation results, since the
backbone's checkpoint was selected using the original validation partition.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from corrector import split_halves
from data import DEFAULT_DATA_DIR, PREPROCESSING, SPLIT_METHOD, get_image_splits
from exit_outputs import ComputeProfile, ExitOutputs
from model import MultiExitCNN, build_model, count_multiply_adds
from rules import confidence_exits, score
from train import DEVICE_CHOICES, select_device
from tune import BUDGETS, THRESHOLDS

FORMAT_VERSION = 1
PENALTIES = (0.0, *np.geomspace(1e-4, 100.0, 181).tolist())


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partition_validation(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed, stratified, disjoint fit/tune/report indices (50/25/25)."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) == 0 or min(np.unique(labels, return_counts=True)[1]) < 4:
        raise ValueError("need at least four validation images per class")
    fit_mask = split_halves(labels, seed=11)
    rest = np.flatnonzero(~fit_mask)
    tune_mask = split_halves(labels[rest], seed=12)
    return np.flatnonzero(fit_mask), rest[tune_mask], rest[~tune_mask]


def prefix_features(hidden: torch.Tensor, logits: torch.Tensor | None, pool_size: int) -> torch.Tensor:
    """Spatial features and, when a probe exit is used, its class probabilities."""
    pooled = F.adaptive_avg_pool2d(hidden, pool_size).flatten(1)
    return pooled if logits is None else torch.cat((pooled, logits.softmax(-1)), dim=1)


class ExitRouter(nn.Module):
    """One MLP predicts correctness at every candidate exit from the same prefix.

    BCE supervises all candidates, including cases where deeper exits become
    wrong again. No monotonic improvement with depth is assumed. Mean and scale
    are fitted on router training images only.
    """

    def __init__(self, input_dim: int, num_exits: int = 10, min_exit: int = 2,
                 probe_exit: int = 2, pool_size: int = 4, hidden: int = 64):
        super().__init__()
        if min(input_dim, hidden, pool_size) < 1 or not 0 <= probe_exit <= num_exits:
            raise ValueError("invalid router dimensions or probe exit")
        if not max(1, probe_exit) <= min_exit <= num_exits:
            raise ValueError("candidate exits must follow the probe")
        self.config = dict(input_dim=input_dim, num_exits=num_exits, min_exit=min_exit,
                           probe_exit=probe_exit, pool_size=pool_size, hidden=hidden)
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("scale", torch.ones(input_dim))
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, num_exits - min_exit + 1))

    @property
    def multiply_adds(self) -> int:
        return sum(m.in_features * m.out_features for m in self.net if isinstance(m, nn.Linear))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net((features - self.mean) / self.scale)


def exit_costs(profile: ComputeProfile, router: ExitRouter) -> np.ndarray:
    """Full-model compute fractions: prefix once, router once, selected head only.

    The probe head is also charged when it differs from the selected head.
    Like the existing accounting, pooling, normalization and activations are
    excluded. No skipped intermediate classifier head is charged.
    """
    cfg = router.config
    if cfg["num_exits"] != profile.num_exits:
        raise ValueError("router and backbone must have the same exit count")
    costs = profile.cumulative(all_heads=False).astype(np.float64)
    costs += router.multiply_adds
    probe = cfg["probe_exit"]
    if probe:
        costs[np.arange(profile.num_exits) != probe - 1] += profile.heads[probe - 1]
    return costs[cfg["min_exit"] - 1:] / profile.full


def choose_exits(correctness: np.ndarray, costs: np.ndarray, penalty: float, min_exit: int = 2) -> np.ndarray:
    """Minimize predicted error + penalty * compute; exact ties choose earlier exits."""
    correctness, costs = np.asarray(correctness), np.asarray(costs)
    if correctness.ndim != 2 or correctness.shape[1:] != costs.shape:
        raise ValueError("need [images, candidate exits] scores and one cost per candidate")
    if (not math.isfinite(penalty) or penalty < 0 or not np.isfinite(correctness).all()
            or not np.isfinite(costs).all() or np.any(np.diff(costs) < 0)
            or np.any((correctness < 0) | (correctness > 1))):
        raise ValueError("invalid correctness, costs or penalty")
    return np.argmin(1.0 - correctness + penalty * costs[None, :], axis=1) + min_exit


@torch.no_grad()
def collect_router_data(model: MultiExitCNN, images: np.ndarray, probe_exit: int = 2,
                        pool_size: int = 4, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """One full pass for supervision/cache only; future logits never enter features."""
    model.eval()
    device = next(model.parameters()).device
    features, outputs = [], []
    if not 0 <= probe_exit <= model.num_exits or len(images) == 0:
        raise ValueError("invalid probe or empty images")
    for start in range(0, len(images), batch_size):
        h = model._stem(torch.from_numpy(images[start:start + batch_size]).to(device))
        feature = prefix_features(h, None, pool_size) if probe_exit == 0 else None
        logits = []
        for number, (block, head) in enumerate(zip(model.blocks, model.heads), 1):
            h = block(h)
            logit = head(h)
            logits.append(logit)
            if number == probe_exit:
                feature = prefix_features(h, logit, pool_size)
        features.append(feature.cpu().numpy())
        outputs.append(torch.stack(logits, dim=1).cpu().numpy())
    return np.concatenate(features), np.concatenate(outputs)


def fit_router(features: np.ndarray, logits: np.ndarray, labels: np.ndarray,
               *, seed: int = 0, epochs: int = 50, hidden: int = 64, probe_exit: int = 2,
               pool_size: int = 4, min_exit: int = 2, batch_size: int = 128,
               lr: float = 0.001) -> tuple[ExitRouter, list[float]]:
    """Fit on these images only, with a fixed schedule and frozen backbone."""
    torch.manual_seed(seed)
    router = ExitRouter(features.shape[1], logits.shape[1], min_exit, probe_exit, pool_size, hidden)
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    targets = torch.from_numpy((logits.argmax(-1)[:, min_exit - 1:] == labels[:, None]).astype(np.float32))
    router.mean.copy_(x.mean(0))
    router.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(x), generator=generator).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(router(x[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        history.append(total / len(x))
    return router.eval(), history


@torch.no_grad()
def predict_routed(model: MultiExitCNN, router: ExitRouter, images: torch.Tensor,
                   costs: np.ndarray, penalty: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose depth once, then reuse the prefix and run only needed blocks/heads.

    No labels, complete forward passes, profiling runs or deeper outputs are
    used to choose the exit. A batch shrinks as images reach their chosen exit.
    """
    if model.training or router.training:
        raise ValueError("put the backbone and router in eval mode before inference")
    model._check_input(images)
    if len(images) == 0:
        raise ValueError("images must be nonempty")
    cfg = router.config
    if cfg["num_exits"] != model.num_exits:
        raise ValueError("router and backbone must have the same exit count")
    h = model._stem(images)
    probe = cfg["probe_exit"]
    for block in model.blocks[:probe]:
        h = block(h)
    probe_logits = model.heads[probe - 1](h) if probe else None
    features = prefix_features(h, probe_logits, cfg["pool_size"])
    probabilities = router(features).sigmoid().cpu().numpy()
    exits = torch.as_tensor(choose_exits(probabilities, costs, penalty, cfg["min_exit"]), device=images.device)
    chosen = h.new_empty((len(images), model.num_classes))
    running = torch.arange(len(images), device=images.device)
    if probe:
        stop = exits == probe
        chosen[stop] = probe_logits[stop]
        running, h = running[~stop], h[~stop]
    for number in range(probe + 1, model.num_exits + 1):
        if len(running) == 0:
            break
        h = model.blocks[number - 1](h)
        stop = exits[running] == number
        if stop.any():
            chosen[running[stop]] = model.heads[number - 1](h[stop])
        running, h = running[~stop], h[~stop]
    return chosen, exits


def subset(outputs: ExitOutputs, indices: np.ndarray) -> ExitOutputs:
    return ExitOutputs(outputs.logits[indices], outputs.labels[indices], outputs.image_indices[indices], outputs.metadata)


def routed_score(outputs: ExitOutputs, exits: np.ndarray, costs: np.ndarray, min_exit: int) -> dict:
    row = score(outputs, exits, all_heads=False)
    row["compute"] = float(costs[exits - min_exit].mean())
    return row


def select_under_budget(points: list[dict], budget: float) -> dict:
    """Pick a real policy under the tuning budget, without interpolating metrics."""
    feasible = [p for p in points if p["compute"] <= budget + 1e-12]
    if not feasible:
        return {"reachable": False, "budget": budget,
                "minimum_compute": min(p["compute"] for p in points)}
    best = max(feasible, key=lambda p: (p["macro_f1"], p["accuracy"], -p["compute"]))
    return {"reachable": True, "budget": budget, **best}


def compare_policies(outputs: ExitOutputs, correctness: np.ndarray, costs: np.ndarray,
                     min_exit: int, tune_indices: np.ndarray, report_indices: np.ndarray) -> dict:
    """Tune on one partition; measure actual predictions on another, once."""
    tuning, reporting = subset(outputs, tune_indices), subset(outputs, report_indices)
    tune_probs, report_probs = tuning.probabilities(), reporting.probabilities()
    router_points = []
    for penalty in PENALTIES:
        exits = choose_exits(correctness[tune_indices], costs, penalty, min_exit)
        router_points.append({"setting": {"penalty": float(penalty)},
                              **routed_score(tuning, exits, costs, min_exit)})
    confidence_points = [{"setting": {"threshold": float(q)},
                          **score(tuning, confidence_exits(tune_probs, q))} for q in (*THRESHOLDS, 1.1)]
    fixed_points = [{"setting": {"exit": k}, **score(tuning, np.full(len(tuning.labels), k), all_heads=False)}
                    for k in range(1, outputs.num_exits + 1)]
    result = {}
    for budget in BUDGETS:
        rows = {}
        for name, points in (("router", router_points), ("confidence", confidence_points), ("fixed", fixed_points)):
            selected = select_under_budget(points, budget)
            if not selected["reachable"]:
                rows[name] = selected
                continue
            setting = selected["setting"]
            if name == "router":
                exits = choose_exits(correctness[report_indices], costs, setting["penalty"], min_exit)
                measured = routed_score(reporting, exits, costs, min_exit)
            elif name == "confidence":
                exits = confidence_exits(report_probs, setting["threshold"])
                measured = score(reporting, exits)
            else:
                exits = np.full(len(reporting.labels), setting["exit"])
                measured = score(reporting, exits, all_heads=False)
            rows[name] = {"reachable": True, "budget": budget, "setting": setting,
                          "tuning": selected, "report": measured}
        result[str(budget)] = rows
    # Label-aware reference only: cheapest correct candidate, or cheapest if all are wrong.
    # This is an accuracy oracle, not a macro-F1 optimum or an inference-time policy.
    correct = reporting.logits.argmax(-1)[:, min_exit - 1:] == reporting.labels[:, None]
    oracle_exits = np.where(correct.any(1), correct.argmax(1), 0) + min_exit
    return {"budgets": result, "tuning_curves": {"router": router_points, "confidence": confidence_points,
                                                  "fixed": fixed_points},
            "full_depth": score(reporting, np.full(len(reporting.labels), outputs.num_exits)),
            "accuracy_oracle_reference": routed_score(reporting, oracle_exits, costs, min_exit)}


def load_backbone(path: Path, device: torch.device) -> tuple[MultiExitCNN, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("model_type") != "multi_exit":
        raise ValueError("expected a multi-exit backbone checkpoint")
    model = build_model(saved["model_config"])
    if not isinstance(model, MultiExitCNN):
        raise ValueError("this experiment supports CNN checkpoints only")
    data = saved["data_config"]
    if data.get("preprocessing") != PREPROCESSING or data.get("split_method") != SPLIT_METHOD:
        raise ValueError("checkpoint uses incompatible preprocessing or validation split")
    model.load_state_dict(saved["model_state"])
    return model.to(device).eval(), saved


def summarize_runs(runs: dict) -> dict:
    summary = {}
    for budget in map(str, BUDGETS):
        summary[budget] = {}
        for name in ("router", "confidence", "fixed"):
            rows = [run["comparison"]["budgets"][budget][name] for run in runs.values()]
            if not all(row["reachable"] for row in rows):
                summary[budget][name] = {"reachable_seeds": sum(row["reachable"] for row in rows)}
                continue
            f1 = np.array([r["report"]["macro_f1"] for r in rows])
            base = np.array([run["comparison"]["budgets"][budget]["confidence"]["report"]["macro_f1"]
                             for run in runs.values()])
            summary[budget][name] = {
                "macro_f1_mean": float(f1.mean()), "macro_f1_sd": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
                "compute_mean": float(np.mean([r["report"]["compute"] for r in rows])),
                "paired_difference_vs_confidence_mean": float((f1 - base).mean()),
                "paired_difference_vs_confidence_sd": float((f1 - base).std(ddof=1)) if len(f1) > 1 else 0.0}
    return summary


def train_experiment(args) -> dict:
    device = select_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    if summary_path.exists():
        raise ValueError(f"{summary_path} exists; choose a new output directory")
    seeds = []
    for path in args.checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        seed = int(saved["training_config"]["seed"])
        if seed in seeds or (args.out_dir / f"seed{seed}").exists():
            raise ValueError("duplicate seed or existing run; choose a new output directory")
        seeds.append(seed)
    runs = {}
    for path, seed in zip(args.checkpoints, seeds):
        start = time.perf_counter()
        model, saved = load_backbone(path, device)
        if not 0 <= args.probe_exit <= model.num_exits:
            raise ValueError("probe-exit must be between 0 (stem) and the last exit")
        cfg = saved["data_config"]
        splits = get_image_splits(data_dir=args.data_dir, demo=cfg["demo"],
                                  val_size=cfg["val_size"], split_seed=cfg["split_seed"],
                                  download=not args.no_download)
        if list(splits.class_names) != saved["class_names"]:
            raise ValueError("checkpoint class names disagree with data")
        features, logits = collect_router_data(model, splits.val_x, args.probe_exit, args.pool_size, args.batch_size)
        fit, tuning, report = partition_validation(splits.val_y)
        minimum = max(2, args.probe_exit)
        router, losses = fit_router(features[fit], logits[fit], splits.val_y[fit], seed=seed,
                                    epochs=args.epochs, hidden=args.hidden, probe_exit=args.probe_exit,
                                    pool_size=args.pool_size, min_exit=minimum, batch_size=args.batch_size, lr=args.lr)
        profile = ComputeProfile.from_dict(count_multiply_adds(model))
        costs = exit_costs(profile, router)
        with torch.no_grad():
            correctness = router(torch.from_numpy(features)).sigmoid().numpy()
        outputs = ExitOutputs(logits, splits.val_y, splits.val_indices,
                              {"split": "val", "multiply_adds": {"stem": profile.stem,
                               "blocks": list(profile.blocks), "heads": list(profile.heads)}})
        comparison = compare_policies(outputs, correctness, costs, minimum, tuning, report)
        directory = args.out_dir / f"seed{seed}"
        directory.mkdir()
        metadata = {"format_version": FORMAT_VERSION, "model_type": "one_shot_exit_router",
                    "backbone": str(path), "backbone_sha256": file_sha256(path), "seed": seed,
                    "router_config": router.config, "data_config": {**cfg, "data_dir": str(args.data_dir)},
                    "runtime": {"torch": str(torch.__version__), "numpy": str(np.__version__),
                                "backbone_device": str(device), "router_training_device": "cpu"},
                    "candidate_compute": costs.tolist(),
                    "router_multiply_adds": router.multiply_adds,
                    "training": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                                 "weight_decay": 0.01, "dropout": 0.1, "seed": seed,
                                 "target": "per-exit correctness", "loss": "binary cross-entropy"},
                    "partitions": {name: splits.val_indices[idx].tolist()
                                   for name, idx in (("fit", fit), ("tune", tuning), ("report", report))},
                    "selected_policies": {b: {name: row.get("setting") for name, row in rows.items()}
                                          for b, rows in comparison["budgets"].items()}}
        torch.save({**metadata, "router_state": router.state_dict()}, directory / "router.pt")
        # Check executable routing against cached predictions for every reported budget.
        router.to(device)
        agreement = {}
        for b, rows in comparison["budgets"].items():
            if not rows["router"]["reachable"]:
                continue
            selected_penalty = rows["router"]["setting"]["penalty"]
            predicted, exits = [], []
            for batch in np.array_split(report, math.ceil(len(report) / args.batch_size)):
                direct, chosen = predict_routed(model, router, torch.from_numpy(splits.val_x[batch]).to(device),
                                                costs, selected_penalty)
                predicted.append(direct.argmax(-1).cpu().numpy())
                exits.append(chosen.cpu().numpy())
            actual_exits = np.concatenate(exits)
            expected_exits = choose_exits(correctness[report], costs, selected_penalty, minimum)
            expected_classes = logits[report, expected_exits - 1].argmax(-1)
            if not (np.array_equal(actual_exits, expected_exits)
                    and np.array_equal(np.concatenate(predicted), expected_classes)):
                raise RuntimeError("routed inference differs from the cached experiment")
            agreement[b] = {"images": len(report), "exits_and_predictions_match": True}
        run = {"metadata": metadata, "train_loss": losses, "comparison": comparison,
               "inference_check": agreement, "seconds": time.perf_counter() - start}
        (directory / "report.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        runs[str(seed)] = run
        print(f"Seed {seed}: fit={len(fit)} tune={len(tuning)} report={len(report)}; {run['seconds']:.1f}s", flush=True)
        for b, rows in comparison["budgets"].items():
            if rows["router"]["reachable"]:
                r, c = rows["router"]["report"], rows["confidence"]["report"]
                print(f"  {float(b):.0%}: router F1={r['macro_f1']:.4f} compute={r['compute']:.3f}; "
                      f"confidence F1={c['macro_f1']:.4f} compute={c['compute']:.3f}", flush=True)
    result = {"experiment": "one-shot exit router", "split": "validation only",
              "warning": "Report images are held out from router fitting and tuning, but were used for backbone checkpoint selection. "
                         "Policies are under budget on tuning; achieved report compute may differ. No test evaluation.",
              "seeds": list(runs), "summary": summarize_runs(runs),
              "reports": {seed: f"seed{seed}/report.json" for seed in runs}}
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved:", summary_path)
    return result


def predict_images(args) -> None:
    bundle = torch.load(args.router, map_location="cpu", weights_only=True)
    if bundle.get("format_version") != FORMAT_VERSION or bundle.get("model_type") != "one_shot_exit_router":
        raise ValueError("unsupported router checkpoint")
    backbone = args.backbone or Path(bundle["backbone"])
    if file_sha256(backbone) != bundle["backbone_sha256"]:
        raise ValueError("router was trained for a different backbone checkpoint")
    policy = bundle["selected_policies"].get(str(args.budget), {}).get("router")
    if policy is None:
        raise ValueError("the selected budget was unreachable during tuning")
    images = np.load(args.images, allow_pickle=False)
    if (images.ndim != 4 or images.shape[1:] != (1, 28, 28) or len(images) == 0
            or not np.issubdtype(images.dtype, np.floating) or not np.isfinite(images).all()
            or images.min() < 0 or images.max() > 1):
        raise ValueError("images.npy must contain float images [N,1,28,28] scaled to [0,1]")
    if args.out.exists():
        raise ValueError(f"{args.out} exists; choose another output")
    device = select_device(args.device)
    model, _ = load_backbone(backbone, device)
    router = ExitRouter(**bundle["router_config"]).to(device).eval()
    router.load_state_dict(bundle["router_state"])
    costs = np.array(bundle["candidate_compute"])
    predicted, exits = [], []
    for start in range(0, len(images), args.batch_size):
        logits, chosen = predict_routed(model, router, torch.from_numpy(images[start:start + args.batch_size].astype(np.float32)).to(device),
                                        costs, policy["penalty"])
        predicted.extend(logits.argmax(-1).cpu().tolist())
        exits.extend(chosen.cpu().tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"predictions": predicted, "exits": exits, "budget": args.budget,
                                    "mean_compute": float(costs[np.array(exits) - router.config["min_exit"]].mean())}, indent=2), encoding="utf-8")
    print("Saved:", args.out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="fit routers and compare on validation only")
    fit.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    fit.add_argument("--out-dir", type=Path, default=Path("experiments/exit_router"))
    fit.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    fit.add_argument("--no-download", action="store_true")
    fit.add_argument("--probe-exit", type=int, default=2, help="0 uses stem features; 2 uses first permitted exit")
    fit.add_argument("--pool-size", type=int, default=4)
    fit.add_argument("--hidden", type=int, default=64)
    fit.add_argument("--epochs", type=int, default=50)
    fit.add_argument("--lr", type=float, default=0.001)
    pred = commands.add_parser("predict", help="route new, unlabeled images in one pass")
    pred.add_argument("--router", type=Path, required=True)
    pred.add_argument("--backbone", type=Path, help="override path; checkpoint hash must still match")
    pred.add_argument("--images", type=Path, required=True)
    pred.add_argument("--budget", type=float, choices=BUDGETS, default=0.6)
    pred.add_argument("--out", type=Path, default=Path("results/router_predictions.json"))
    for command in (fit, pred):
        command.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args(argv)
    if args.threads < 1 or args.batch_size < 1:
        p.error("threads and batch-size must be positive")
    if args.command == "train" and (min(args.epochs, args.hidden, args.pool_size) < 1 or args.probe_exit < 0
                                     or not math.isfinite(args.lr) or args.lr <= 0):
        p.error("invalid epochs, hidden, pool-size, probe-exit or learning rate")
    torch.set_num_threads(args.threads)
    try:
        return train_experiment(args) if args.command == "train" else predict_images(args)
    except ValueError as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
