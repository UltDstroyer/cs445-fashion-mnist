"""Early-exit failure prediction (Kubaty et al., 2026): the EEFP score and confidence correctors.

Ideal stopping target. Exit m is a good place to stop for an image if exit m is
right, or if no later exit (m..last) is right, so going on cannot help:
    target[m] = correct[m] or not any(correct[m:])
It is always 1 at the last exit.

EEFP score. For each exit, the AUROC of a confidence score against that target:
the chance that a randomly chosen good-to-stop image gets a higher score than a
randomly chosen bad-to-stop one (ties count half). It is undefined at the last
exit, where the target is always 1.

Confidence corrector ("history" variant, their eq. 4). For each exit m from 2 to
the second-to-last, a small MLP (inputs -> 128 -> 1) reads the probabilities that
exits 1..m give to the top-5 classes of exit m (5m numbers) and predicts the
target with binary cross-entropy. The corrector rule stops at the first exit
from 2 onward whose corrector output reaches a threshold, and otherwise at the
last exit. Each corrector costs 5m*128 + 128 = 640m + 128 multiply-adds, charged
at every exit the rule checks.

Data. Correctors must be trained on images the network did not train on, and
their threshold tuned on images the correctors did not train on. The validation
split is therefore halved, stratified by class with a fixed seed: correctors train
on half A and the corrector rule is tuned on half B. The other rules keep their
tuning on all validation images. The test split is refused.

    python corrector.py results/cnn_final_seed0_val_outputs.npz [more seeds...]

writes results/correctors/<name>_correctors.npz (the trained correctors, numpy
only) and <name>_eefp.json (EEFP per exit on half B, for top-class confidence and
for the corrector).
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

TOP_K = 5
HIDDEN = 128
EPOCHS = 50
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
HALF_SPLIT_SEED = 11
FORMAT_VERSION = 1


def stop_targets(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Ideal stopping decision per image and exit, [images, exits] bool (their eq. 2)."""
    correct = probabilities.argmax(axis=-1) == np.asarray(labels)[:, None]
    some_later_correct = np.flip(np.logical_or.accumulate(np.flip(correct, axis=1), axis=1), axis=1)
    return correct | ~some_later_correct


def auroc(scores: np.ndarray, targets: np.ndarray) -> float:
    """Area under the ROC curve (ties count half); NaN if only one class is present."""
    scores, targets = np.asarray(scores, dtype=float), np.asarray(targets, dtype=bool)
    positives, negatives = targets.sum(), (~targets).sum()
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):  # average ranks over runs of tied scores
        end = start
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return float((ranks[targets].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def eefp(scores: np.ndarray, targets: np.ndarray) -> list:
    """EEFP score for every exit but the last ([images, exits] scores and targets)."""
    return [auroc(scores[:, m], targets[:, m]) for m in range(scores.shape[1] - 1)]


def history_features(probabilities: np.ndarray, exit_number: int, k: int = TOP_K) -> np.ndarray:
    """Probabilities from exits 1..m of exit m's top-k classes, [images, m*k] (their eq. 4)."""
    m = exit_number
    top = np.argsort(-probabilities[:, m - 1], axis=1, kind="stable")[:, :k]  # [images, k]
    picked = np.take_along_axis(probabilities[:, :m], top[:, None, :].repeat(m, axis=1), axis=2)
    return picked.reshape(len(probabilities), m * k).astype(np.float32)


def corrector_exits_range(num_exits: int) -> range:
    """Exits that get a corrector: 2 to the second-to-last (exit 1 cannot stop; the last always does)."""
    return range(2, num_exits)


def multiply_adds(num_exits: int, k: int = TOP_K, hidden: int = HIDDEN) -> list:
    """Corrector multiply-adds charged at each exit (0 where there is no corrector)."""
    return [(k * m * hidden + hidden) if m in corrector_exits_range(num_exits) else 0
            for m in range(1, num_exits + 1)]


def split_halves(labels: np.ndarray, seed: int = HALF_SPLIT_SEED) -> np.ndarray:
    """Boolean mask of half A (corrector training), stratified by class; the rest is half B."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    in_a = np.zeros(len(labels), dtype=bool)
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        in_a[rng.permutation(members)[: len(members) // 2]] = True
    return in_a


def train_correctors(probabilities: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    """Train one corrector per exit 2..last-1 on these images; returns numpy weights per exit."""
    import torch

    targets = stop_targets(probabilities, labels)
    weights = {}
    for m in corrector_exits_range(probabilities.shape[1]):
        torch.manual_seed(seed * 1000 + m)
        x = torch.from_numpy(history_features(probabilities, m))
        y = torch.from_numpy(targets[:, m - 1].astype(np.float32))
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        generator = torch.Generator().manual_seed(seed * 1000 + m)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(x), generator=generator).split(BATCH_SIZE):
                optimizer.zero_grad()
                loss_fn(net(x[batch]).squeeze(1), y[batch]).backward()
                optimizer.step()
        weights[m] = {name: tensor.detach().numpy().astype(np.float64).copy()
                      for name, tensor in zip(("w1", "b1", "w2", "b2"), net.parameters())}
    return weights


def corrector_scores(probabilities: np.ndarray, weights: dict) -> np.ndarray:
    """Corrector outputs (stopping probabilities), [images, exits]; 0 at exit 1, 1 at the last exit."""
    scores = np.zeros(probabilities.shape[:2])
    scores[:, -1] = 1.0
    for m, w in weights.items():
        hidden = np.maximum(history_features(probabilities, m).astype(np.float64) @ w["w1"].T + w["b1"], 0)
        logits = hidden @ w["w2"].T[:, 0] + w["b2"][0]
        scores[:, m - 1] = 1 / (1 + np.exp(-logits))
    return scores


def save_correctors(path: Path, weights: dict, metadata: dict) -> None:
    arrays = {f"exit{m}_{name}": value for m, w in weights.items() for name, value in w.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.savez(handle, metadata=np.array(json.dumps({"format_version": FORMAT_VERSION, **metadata})), **arrays)


@lru_cache(maxsize=16)
def load_correctors(path: str) -> tuple[dict, dict]:
    """(weights per exit, metadata); cached because the rule loads it for every setting."""
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        weights = {}
        for key in saved.files:
            if key.startswith("exit"):
                exit_part, name = key.split("_")
                weights.setdefault(int(exit_part[4:]), {})[name] = saved[key]
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} has an unsupported format version")
    return dict(sorted(weights.items())), metadata


def correctors_path_for(outputs_path: Path, directory: Path = Path("results/correctors")) -> Path:
    return directory / (Path(outputs_path).stem.removesuffix("_val_outputs") + "_correctors.npz")


def tuning_half(outputs, correctors_metadata: dict):
    """The validation images the correctors did not train on (half B), as ExitOutputs."""
    from exit_outputs import ExitOutputs
    trained_on = np.isin(outputs.image_indices, correctors_metadata["trained_on_image_indices"])
    if trained_on.sum() != len(correctors_metadata["trained_on_image_indices"]):
        raise ValueError("these outputs do not contain the images the correctors were trained on")
    keep = ~trained_on
    return ExitOutputs(outputs.logits[keep], outputs.labels[keep], outputs.image_indices[keep], outputs.metadata)


def main(argv=None):
    from exit_outputs import load_exit_outputs

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outputs", type=Path, nargs="+", help="Validation outputs from evaluate.py, one per seed (.npz)")
    p.add_argument("--out-dir", type=Path, default=Path("results/correctors"))
    args = p.parse_args(argv)
    for path in args.outputs:
        outputs = load_exit_outputs(path)
        if outputs.metadata.get("split") != "val":
            p.error(f"{path} is not from the validation split; correctors train on validation only")
        probabilities = outputs.probabilities()
        in_a = split_halves(outputs.labels)
        seed = int((outputs.metadata.get("training_config") or {}).get("seed", 0))
        weights = train_correctors(probabilities[in_a], outputs.labels[in_a], seed)
        out = correctors_path_for(path, args.out_dir)
        save_correctors(out, weights, {
            "outputs": str(path), "checkpoint": outputs.metadata.get("checkpoint"), "seed": seed,
            "half_split_seed": HALF_SPLIT_SEED, "top_k": TOP_K, "hidden": HIDDEN, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY,
            "multiply_adds": multiply_adds(outputs.num_exits),
            "trained_on_image_indices": outputs.image_indices[in_a].tolist(),
        })
        load_correctors.cache_clear()

        b = ~in_a
        targets = stop_targets(probabilities[b], outputs.labels[b])
        confidence = probabilities[b].max(axis=-1)
        corrected = corrector_scores(probabilities[b], weights)
        report = {"outputs": str(path), "images": int(b.sum()), "half": "B (not used to train the correctors)",
                  "stop_target_rate": targets.mean(axis=0)[:-1].tolist(),
                  "eefp_confidence": eefp(confidence, targets),
                  "eefp_corrector": [float("nan")] + eefp(corrected, targets)[1:]}
        out.with_name(out.stem.removesuffix("_correctors") + "_eefp.json").write_text(
            json.dumps(report, indent=1), encoding="utf-8")
        print(f"\n{path.name}: correctors trained on {in_a.sum()} images; EEFP on the other {b.sum()}")
        print(" exit  stop-target rate  EEFP confidence  EEFP corrector")
        for m in range(outputs.num_exits - 1):
            print(f"  {m + 1:2d}       {report['stop_target_rate'][m]:.3f}            "
                  f"{report['eefp_confidence'][m]:.3f}          {report['eefp_corrector'][m]:.3f}")
        print("Saved:", out)


if __name__ == "__main__":
    main()
