"""Optional learned-exit run. Status: falls short of the confidence baseline.

python -m experimental.learned_exit --assets results/exit_selector_assets
See experimental/README.md for the pinned assets. Training and full studies
remain on the experiment branch; this runner reads only training-partition IDXs.
"""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from exit_outputs import ComputeProfile, macro_f1, softmax
from model import MultiExitCNN, build_model, count_multiply_adds

SOURCE_COMMIT = 'f85599c3faded4069103147a7ba9d375469a9d08'
STATUS = 'falls_short_of_confidence_baseline'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predicted_errors(bundle, logits):
    x = logits.softmax(-1).cpu().numpy().astype(np.float32)
    result = np.broadcast_to(np.asarray(bundle['initial'], dtype=float), (len(x), len(bundle['initial']))).copy()
    for tree in bundle['trees']:
        left, right = np.array(tree['left']), np.array(tree['right'])
        features, thresholds = np.array(tree['feature']), np.array(tree['threshold'])
        nodes = np.zeros(len(x), dtype=np.int64)
        while True:
            active = np.flatnonzero(left[nodes] != -1)
            if not len(active):
                break
            n = nodes[active]
            nodes[active] = np.where(x[active, features[n]] <= thresholds[n], left[n], right[n])
        result += bundle['lr'] * np.asarray(tree['values'])[nodes]
    return np.clip(result, 0, 1)


def choose_exit(errors, margin, candidates):
    candidates = np.asarray(candidates)
    if (not np.isfinite(margin) or margin < 0 or errors.ndim != 2
            or errors.shape[1] != len(candidates) or not np.isfinite(errors).all()
            or candidates.tolist() != sorted(set(candidates)) or candidates.min() < 2):
        raise ValueError('invalid margin, errors or candidate exits')
    return candidates[(errors <= errors.min(-1, keepdims=True) + margin).argmax(-1)]


@torch.no_grad()
def predict(model, bundle, images, margin):
    """Choose once at exit 2; reuse the prefix and skip unused heads."""
    if model.training:
        raise ValueError('inference requires eval mode')
    model._check_input(images)
    h = model.blocks[1](model.blocks[0](model._stem(images)))
    probe = model.heads[1](h)
    exits = torch.from_numpy(choose_exit(predicted_errors(bundle, probe), margin, bundle['candidates']))
    chosen = probe.new_empty((len(images), model.num_classes))
    stopped = exits == 2
    chosen[stopped] = probe[stopped]
    running, h = torch.arange(len(images))[~stopped], h[~stopped]
    for number in range(3, model.num_exits + 1):
        if not len(running):
            break
        h = model.blocks[number - 1](h)
        stopped = exits[running] == number
        if stopped.any():
            chosen[running[stopped]] = model.heads[number - 1](h[stopped])
        running, h = running[~stopped], h[~stopped]
    return chosen, exits


def training_subset(data_dir, protocol):
    """No test split option: open only the two official training IDX files."""
    root = Path(data_dir) / 'FashionMNIST/raw'
    def read(name):
        path = root / name
        return path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix('.gz').read_bytes())
    pixels, targets = read('train-images-idx3-ubyte'), read('train-labels-idx1-ubyte')
    if (struct.unpack('>IIII', pixels[:16]) != (2051, 60000, 28, 28)
            or struct.unpack('>II', targets[:8]) != (2049, 60000)
            or hashlib.sha256(pixels + targets).hexdigest() != protocol['training_data_sha256']):
        raise ValueError('training corpus differs from the recorded experiment')
    parts = protocol['partitions']
    if (set(parts) != {'backbone', 'fit', 'tune', 'report'}
            or not np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(60000))):
        raise ValueError('development partitions must be disjoint training-image IDs')
    ids = np.array(parts['report'])
    x = np.frombuffer(pixels, np.uint8, offset=16).reshape(60000, 1, 28, 28)[ids].astype(np.float32) / 255
    return x, np.frombuffer(targets, np.uint8, offset=8)[ids].astype(np.int64)


def load_run(assets, seed, budget):
    study = assets / 'experiments/router_study'
    selected = assets / 'experiments/early_exit_margin'
    model_path = assets / f'experiments/boosted_exit_router/seed{seed}/deeper_100.json'
    checkpoint = study / f'seed{seed}/backbone.pt'
    hashes = json.loads((selected / 'selection_manifest.json').read_text())['files']
    for name in ['margin_selection.json', 'tuning.json']:
        if sha256(selected / f'seed{seed}/{name}') != hashes[f'seed{seed}/{name}']:
            raise ValueError('selected policy differs from the recorded experiment')
    bundle = json.loads(model_path.read_text())
    policy = json.loads((selected / f'seed{seed}/margin_selection.json').read_text())
    tuning = json.loads((selected / f'seed{seed}/tuning.json').read_text())
    if (sha256(model_path) != policy['model_sha256'] or sha256(checkpoint) != bundle['backbone_hash']
            or sha256(study / 'protocol.json') != bundle['study_protocol_hash']):
        raise ValueError('model, checkpoint and protocol do not match')
    operating = policy['policies'][str(budget)]
    if operating['weight'] != 0 or operating['lower'] != operating['upper']:
        raise ValueError('this optional run requires a deterministic margin policy')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = build_model(saved['model_config']).eval()
    if not isinstance(model, MultiExitCNN):
        raise ValueError('the optional run requires its recorded CNN')
    model.load_state_dict(saved['model_state'])
    threshold = tuning['selections']['confidence_ceiling'][str(budget)]['setting']['threshold']
    return model, bundle, operating['lower']['margin'], threshold


def run(args):
    if args.out.exists():
        raise ValueError('output exists; choose another --out')
    protocol = json.loads((args.assets / 'experiments/router_study/protocol.json').read_text())
    x, labels = training_subset(args.data_dir, protocol)
    per_seed = {}
    for seed in args.seeds:
        model, bundle, margin, threshold = load_run(args.assets, seed, args.budget)
        profile = ComputeProfile.from_dict(count_multiply_adds(model))
        predictions, exits = {'learned': [], 'confidence': []}, {'learned': [], 'confidence': []}
        for start in range(0, len(x), 128):
            images = torch.from_numpy(x[start:start + 128])
            learned, chosen = predict(model, bundle, images, margin)
            baseline, stopped = model.predict_sequential(images, lambda n, h: torch.from_numpy(
                softmax(h[:, -1].cpu().numpy()).max(-1) >= threshold), min_exit=2)
            for name, logits, numbers in [('learned', learned, chosen), ('confidence', baseline, stopped)]:
                predictions[name].extend(logits.argmax(-1).tolist())
                exits[name].extend(numbers.tolist())
        rows = {}
        for name in predictions:
            numbers = np.array(exits[name])
            costs = profile.cumulative(all_heads=name == 'confidence')[numbers - 1].astype(float)
            if name == 'learned':
                costs += len(bundle['trees']) * len(bundle['candidates']) + profile.heads[1] * (numbers != 2)
            rows[name] = dict(accuracy=float((np.array(predictions[name]) == labels).mean()),
                              macro_f1=macro_f1(labels, np.array(predictions[name]), model.num_classes),
                              compute=float(costs.mean() / profile.full))
        per_seed[str(seed)] = rows
    summary = {name: {key + '_mean': float(np.mean([r[name][key] for r in per_seed.values()]))
                      for key in ['accuracy', 'macro_f1', 'compute']} for name in ['learned', 'confidence']}
    result = dict(model='optional learned exit selector', status=STATUS, source_commit=SOURCE_COMMIT,
                  data_scope='reused development reporting subset of official training images; no tuning or test evaluation',
                  budget_ceiling=args.budget, images_per_seed=len(labels), per_seed=per_seed, summary=summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, default=Path('results/exit_selector_assets'))
    p.add_argument('--data-dir', type=Path, default=Path('data/vision'))
    p.add_argument('--budget', type=float, choices=[.4, .6, .8], default=.6)
    p.add_argument('--seeds', type=int, nargs='+', choices=range(5), default=list(range(5)))
    p.add_argument('--out', type=Path, default=Path('results/optional_learned_exit.json'))
    p.add_argument('--threads', type=int, default=1)
    args = p.parse_args(argv)
    if args.threads < 1 or len(args.seeds) != len(set(args.seeds)):
        p.error('threads must be positive and seeds unique')
    torch.set_num_threads(args.threads)
    return run(args)


if __name__ == '__main__':
    main()
