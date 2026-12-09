"""Independent data protocol and fresh backbones for learned-router ablations.

Only the official training partition is read. The official test files are never
opened. Backbone gradients, router gradients, tuning and reporting have explicit
disjoint image IDs. Backbones may select epochs on the tuning partition.
"""

import argparse
import gzip
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from data import FASHION_CLASSES, stratified_split_indices
from model import MultiExitCNN
from train import evaluate_split, make_loader, multi_exit_loss, save_atomically

SPLIT_SEED = 20261209
PARTITION_SEED = 1441


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")


def read_official_training(data_dir):
    """Read local publisher IDX training files, with no test-data access."""
    root = Path(data_dir) / "FashionMNIST/raw"

    def read(name):
        path = root / name
        return path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix + ".gz").read_bytes())

    pixels, targets = read("train-images-idx3-ubyte"), read("train-labels-idx1-ubyte")
    magic, n, h, w = struct.unpack(">IIII", pixels[:16])
    label_magic, label_n = struct.unpack(">II", targets[:8])
    if (magic, label_magic, n, label_n, h, w) != (2051, 2049, 60000, 60000, 28, 28):
        raise ValueError("expected the official 60,000-image Fashion-MNIST training partition")
    if len(pixels) != 16 + n * h * w or len(targets) != 8 + n:
        raise ValueError("invalid training IDX lengths")
    x = np.frombuffer(pixels, np.uint8, offset=16).reshape(n, 1, h, w).astype(np.float32) / 255.0
    y = np.frombuffer(targets, np.uint8, offset=8).astype(np.int64)
    if np.bincount(y, minlength=10).tolist() != [6000] * 10:
        raise ValueError("unexpected training labels")
    digest = hashlib.sha256(pixels + targets).hexdigest()
    return x, y, digest


def study_partitions(labels, backbone_size=48000, fit_size=8000, tune_size=2000, report_size=2000):
    """Return original image IDs for four disjoint, stratified partitions."""
    if sum((backbone_size, fit_size, tune_size, report_size)) != len(labels):
        raise ValueError("partition sizes must cover the dataset exactly")
    backbone, reserved = stratified_split_indices(labels, len(labels) - backbone_size, SPLIT_SEED)
    fit = []
    tune = []
    report = []
    rng = np.random.default_rng(PARTITION_SEED)
    classes = np.unique(labels)
    if any(n % len(classes) for n in (fit_size, tune_size, report_size)):
        raise ValueError("partition sizes must be divisible by class count")
    a, b = fit_size // len(classes), tune_size // len(classes)
    for c in classes:
        indices = rng.permutation(reserved[labels[reserved] == c])
        fit.extend(indices[:a])
        tune.extend(indices[a:a+b])
        report.extend(indices[a+b:])
    parts = {"backbone": backbone, "fit": np.sort(fit), "tune": np.sort(tune), "report": np.sort(report)}
    if not np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(labels))):
        raise RuntimeError("partitions overlap or do not cover the dataset")
    return parts


def small_fit_indices(labels, fit_ids, count=3000):
    rng = np.random.default_rng(1981)
    classes = np.unique(labels)
    if count % len(classes):
        raise ValueError("small fit count must be class-balanced")
    return np.sort(np.concatenate([rng.permutation(fit_ids[labels[fit_ids] == c])[:count // len(classes)]
                                   for c in classes]))


def make_protocol(labels, digest):
    parts = study_partitions(labels)
    return {
        "version": 1, "dataset": "Fashion-MNIST official training partition only",
        "training_data_sha256": digest, "split_seed": SPLIT_SEED, "partition_seed": PARTITION_SEED,
        "partitions": {name: ids.tolist() for name, ids in parts.items()},
        "small_fit_ids": small_fit_indices(labels, parts["fit"]).tolist(),
        "seeds": [0, 1, 2, 3, 4], "backbone_epochs": 30, "router_epochs": 50,
        "budgets": [0.4, 0.6, 0.8], "primary_budget": 0.6,
        "variants": {
            "baseline": dict(objective="bce", features="base", candidates=[2,3,4,5,6,7,8,9,10], fit_images=3000),
            "objective": dict(objective="policy", features="base", candidates=[2,3,4,5,6,7,8,9,10], fit_images=3000),
            "history": dict(objective="bce", features="history", candidates=[2,3,4,5,6,7,8,9,10], fit_images=3000),
            "fewer_exits": dict(objective="bce", features="base", candidates=[2,4,6,10], fit_images=3000),
            "more_data": dict(objective="bce", features="base", candidates=[2,3,4,5,6,7,8,9,10], fit_images=8000),
            "combined": dict(objective="policy", features="history", candidates=[2,4,6,10], fit_images=8000),
        },
        "budget_matching": "Neighbouring policies ordered by tuning compute; randomized mixing; exact F1 of realized predictions.",
        "success": "At 60% compute: mean paired F1 gain vs confidence >= 0.001 and larger than its across-seed SD; "
                   "mean achieved compute no more than confidence + 0.01. Descriptive exploratory criterion, not a significance test.",
        "fallback": "If none of the five neural changes passes, start staged gradient-boosted exit selection: "
                    "constant reference, 20 depth-1 trees, 50 depth-2 trees, then 100 depth-3 trees; "
                    "train/tune on the same disjoint partitions and report all stages without retuning.",
        "limitations": "Fresh models have disjoint report images, but this is still exploratory reuse of the Fashion-MNIST training corpus. "
                        "The official test partition is not opened. Both backbone epoch selection and policy selection use tuning images."
    }


def prepare_backbones(args):
    torch.set_num_threads(args.threads)
    x, y, digest = read_official_training(args.data_dir)
    protocol = make_protocol(y, digest)
    root = Path(args.out_dir)
    protocol_path = root / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("existing protocol differs; use a fresh output directory")
    else:
        write_json(protocol_path, protocol)
    ids = {n: np.array(v) for n, v in protocol["partitions"].items()}
    config = dict(architecture="cnn", input_shape=[1,28,28], channels=[16,32], downsample_at=4,
                  num_exits=10, num_classes=10)
    for seed in args.seeds:
        folder = root / f"seed{seed}"
        checkpoint, progress = folder / "backbone.pt", folder / "progress.pt"
        history_path = folder / "backbone_history.json"
        torch.manual_seed(seed)
        model = MultiExitCNN()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        first, history, best = 1, [], (-float("inf"), -float("inf"))
        if progress.exists():
            saved = torch.load(progress, weights_only=True, map_location="cpu")
            model.load_state_dict(saved["state"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            first, history, best = saved["epoch"]+1, saved["history"], tuple(saved["best"])
        if first > protocol["backbone_epochs"]:
            print(f"Seed {seed}: backbone complete", flush=True)
            continue
        loader = make_loader(x[ids["backbone"]], y[ids["backbone"]], args.batch_size, shuffle=True)
        tune_x, tune_y = x[ids["tune"]], y[ids["tune"]]
        for epoch in range(first, protocol["backbone_epochs"]+1):
            start = time.perf_counter()
            model.train()
            total = 0.0
            for images, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = multi_exit_loss(model(images), labels)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(images)
            scores = evaluate_split(model, tune_x, tune_y, torch.device("cpu"), args.batch_size)
            row = dict(epoch=epoch, train_loss=total/len(ids["backbone"]), tuning=scores,
                       seconds=time.perf_counter()-start)
            history.append(row)
            key = (scores["mean_macro_f1"], -scores["loss"])
            if key > best:
                best = key
                save_atomically({"model_type":"multi_exit", "model_state":model.state_dict(), "model_config":config,
                                 "data_config":{"dataset":"fashion-mnist", "demo":False, "data_dir":str(args.data_dir),
                                                "val_size":12000, "split_seed":SPLIT_SEED,
                                                "split_method":"stratified", "preprocessing":"scale-0-1"},
                                 "training_config":{"seed":seed,"epochs":30,"device":"cpu","batch_size":args.batch_size,
                                                    "lr":.001,"weight_decay":.0001,"study_protocol":str(protocol_path)},
                                 "class_names":list(FASHION_CLASSES), "epoch":epoch,
                                 "val_mean_macro_f1":scores["mean_macro_f1"]}, checkpoint)
            save_atomically({"epoch":epoch,"state":model.state_dict(),"optimizer":optimizer.state_dict(),
                             "rng":torch.get_rng_state(),"history":history,"best":list(best)}, progress)
            write_json(history_path, {"seed":seed,"selection":"tuning mean F1, loss breaks ties","history":history})
            print(f"Seed {seed} epoch {epoch:02d}/30: train={row['train_loss']:.4f}, "
                  f"tune F1={scores['mean_macro_f1']:.4f}, last={scores['exit_macro_f1'][-1]:.4f}, "
                  f"{row['seconds']:.1f}s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("data/vision"))
    p.add_argument("--out-dir",type=Path,default=Path("experiments/router_study"))
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2,3,4])
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=128)
    args=p.parse_args(argv)
    if args.threads<1 or args.batch_size<1 or any(s not in range(5) for s in args.seeds):
        p.error("invalid threads, batch size or seed")
    prepare_backbones(args)


if __name__ == "__main__":
    main()
