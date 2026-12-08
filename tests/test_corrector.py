import json

import numpy as np
import pytest
import torch

import corrector
import tune
from exit_outputs import ExitOutputs, save_exit_outputs
from model import MultiExitCNN
from rules import first_stop, score

CNN_COUNTS = {"stem": 28_224, "blocks": [451_584] * 3 + [250_880] + [451_584] * 6, "heads": [160] * 3 + [320] * 7}


def _probabilities(classes, num_classes=3):
    """One-hot-ish probabilities (0.8 on the given class) for [images][exits] class lists."""
    classes = np.array(classes)
    p = np.full(classes.shape + (num_classes,), 0.2 / (num_classes - 1))
    np.put_along_axis(p, classes[..., None], 0.8, axis=-1)
    return p


def test_stop_targets_follow_the_papers_definition():
    labels = np.array([0, 0, 0, 0])
    probabilities = _probabilities([
        [0, 0, 0, 0],  # right everywhere: stop anywhere
        [1, 1, 0, 0],  # wrong, then right from exit 3: stopping at 1-2 loses
        [1, 1, 1, 1],  # never right: stopping anywhere loses nothing
        [0, 1, 1, 1],  # right only at exit 1: going on cannot help after exit 1
    ])
    assert corrector.stop_targets(probabilities, labels).tolist() == [
        [True, True, True, True],
        [False, False, True, True],
        [True, True, True, True],
        [True, True, True, True],
    ]
    probabilities = _probabilities([[1, 0, 1, 0]])  # right at exits 2 and 4
    assert corrector.stop_targets(probabilities, np.array([0])).tolist() == [[False, True, False, True]]


def test_auroc_matches_counting_pairs_with_ties():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 6, 200).astype(float)  # many ties
    targets = rng.random(200) < 0.6
    pos, neg = scores[targets], scores[~targets]
    expected = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    assert corrector.auroc(scores, targets) == pytest.approx(expected)
    assert corrector.auroc([0.1, 0.9], [False, True]) == 1.0
    assert np.isnan(corrector.auroc([0.1, 0.9], [True, True]))


def test_history_features_take_exit_ms_top_classes_from_every_exit_so_far():
    p = np.array([[[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1], [0.2, 0.1, 0.4, 0.3]]])
    features = corrector.history_features(p, 3, k=2)  # exit 3's top two classes: 2, then 3
    assert features[0].tolist() == pytest.approx([0.3, 0.4, 0.2, 0.1, 0.4, 0.3])
    assert corrector.history_features(np.random.default_rng(0).random((7, 10, 10)), 4).shape == (7, 20)


def test_corrector_compute_matches_the_papers_count():
    counts = corrector.multiply_adds(10)
    assert counts[0] == 0 and counts[-1] == 0  # no corrector at exit 1 or the last exit
    assert counts[1:9] == [640 * m + 128 for m in range(2, 10)]


def test_halves_are_stratified_and_fixed():
    labels = np.repeat(np.arange(10), 600)
    a = corrector.split_halves(labels)
    assert a.sum() == 3000 and all(a[labels == c].sum() == 300 for c in range(10))
    assert np.array_equal(a, corrector.split_halves(labels))
    assert not np.array_equal(a, corrector.split_halves(labels, seed=12))


def test_extra_compute_is_charged_for_every_exit_checked():
    outputs = _outputs()
    exits = np.array([2] * 150 + [10] * 150)
    extra = corrector.multiply_adds(10)
    base = score(outputs, exits)["compute"]
    charged = score(outputs, exits, extra_multiply_adds=extra)["compute"]
    full = outputs.compute_profile().full
    assert charged - base == pytest.approx((0.5 * extra[1] + 0.5 * sum(extra)) / full)
    with pytest.raises(ValueError):
        score(outputs, exits, extra_multiply_adds=[1, 2])


def _outputs(seed=0, images=300, split="val"):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(10), images // 10)
    logits = rng.normal(size=(images, 10, 10)).astype(np.float32)
    logits[np.arange(images), :, labels] += np.linspace(0.5, 4, 10)[None, :]
    return ExitOutputs(logits, labels, np.arange(images) + 1000 * seed,
                       {"split": split, "multiply_adds": CNN_COUNTS, "training_config": {"seed": seed}})


def test_training_repeats_exactly_and_the_numpy_scorer_matches_torch():
    outputs = _outputs()
    p = outputs.probabilities()
    first = corrector.train_correctors(p, outputs.labels, seed=3)
    second = corrector.train_correctors(p, outputs.labels, seed=3)
    assert sorted(first) == list(range(2, 10))
    for m in first:
        for name in first[m]:
            np.testing.assert_array_equal(first[m][name], second[m][name])
    scores = corrector.corrector_scores(p, first)
    assert (scores[:, 0] == 0).all() and (scores[:, -1] == 1).all()
    w = first[5]
    net = torch.nn.Sequential(torch.nn.Linear(25, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1)).double()
    with torch.no_grad():
        for param, name in zip(net.parameters(), ("w1", "b1", "w2", "b2")):
            param.copy_(torch.from_numpy(w[name]))
        expected = torch.sigmoid(net(torch.from_numpy(corrector.history_features(p, 5)).double())).squeeze(1)
    np.testing.assert_allclose(scores[:, 4], expected.numpy(), rtol=1e-6)


def test_corrector_rule_on_saved_outputs_matches_sequential_inference(tmp_path):
    torch.manual_seed(0)
    model = MultiExitCNN().eval()
    x = torch.randn(64, 1, 28, 28) * torch.rand(64, 1, 1, 1) * 3
    with torch.no_grad():
        saved = model(x).numpy()
    labels = np.random.default_rng(0).integers(0, 10, 64)  # any labels will do; the rule never sees them
    p = ExitOutputs(saved, labels, np.arange(64), {}).probabilities()
    weights = corrector.train_correctors(p, labels, seed=0)
    scores = corrector.corrector_scores(p, weights)
    threshold = float(np.quantile(scores[:, 1], 0.5))  # about half stop at exit 2, the rest later
    expected = first_stop(scores >= threshold)

    def stop(n, history):
        if n >= 10:
            return torch.ones(len(history), dtype=torch.bool)
        probs = history.softmax(-1).numpy()
        return torch.as_tensor(corrector.corrector_scores(np.concatenate(
            [probs, np.zeros((len(probs), 10 - n, 10))], axis=1), weights)[:, n - 1] >= threshold)

    with torch.no_grad():
        _, exits = model.predict_sequential(x, stop, min_exit=2)
    assert exits.tolist() == expected.tolist()
    assert len(set(expected.tolist())) > 1


def test_main_trains_on_half_a_and_tune_uses_only_half_b(tmp_path):
    paths = []
    for s in (0, 1):
        o = _outputs(seed=s)
        paths.append(tmp_path / f"cnn_seed{s}_val_outputs.npz")
        save_exit_outputs(paths[-1], o.logits, o.labels, o.image_indices, o.metadata)
    folder = tmp_path / "correctors"
    corrector.main([*map(str, paths), "--out-dir", str(folder)])
    weights, meta = corrector.load_correctors(str(folder / "cnn_seed0_correctors.npz"))
    assert len(meta["trained_on_image_indices"]) == 150 and sorted(weights) == list(range(2, 10))
    eefp = json.loads((folder / "cnn_seed0_eefp.json").read_text())
    assert eefp["images"] == 150 and len(eefp["eefp_confidence"]) == 9

    out = tmp_path / "tuning.json"
    tune.main([*map(str, paths), "--out", str(out), "--correctors", str(folder)])
    result = json.loads(out.read_text())
    seed0 = result["per_seed"]["0"]
    assert seed0["corrector"]["images"] == 150 and seed0["confidence"]["images"] == 300
    assert "corrector" in result["summary"] and result["rules"]["corrector"] == "EEFP corrector"
    # Never stopping early costs the full network plus every corrector.
    assert seed0["corrector"]["points"][-1]["compute"] == pytest.approx(1 + sum(corrector.multiply_adds(10)) / 4_346_080)

    # Recorded settings name the corrector file, so other outputs reuse it without retraining.
    recorded = {"corrector": seed0["corrector"]["budgets"]}
    applied = tune.apply_recorded(_outputs(seed=5), recorded)["corrector"]["0.6"]
    assert applied["lower"]["setting"] == recorded["corrector"]["0.6"]["lower"]["setting"]

    o = _outputs(seed=2, split="test")
    test_path = tmp_path / "x_test_outputs.npz"
    save_exit_outputs(test_path, o.logits, o.labels, o.image_indices, o.metadata)
    with pytest.raises(SystemExit):
        corrector.main([str(test_path), "--out-dir", str(folder)])
