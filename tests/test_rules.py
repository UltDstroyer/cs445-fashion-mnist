import json
from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate
import logistic
import sweep
import train
from exit_outputs import ExitOutputs, load_exit_outputs
from model import MultiExitCNN
from rules import (beem_exits, beem_scores, confidence_agreement_exits, confidence_exits, confidence_stability_exits, first_stop,
                   fixed_exit, largest_probability_change, never_stop, patience_exits, predictions_at, score,
                   unchanged_transitions)

CNN_COUNTS = {"stem": 28_224, "blocks": [451_584] * 3 + [250_880] + [451_584] * 6, "heads": [160] * 3 + [320] * 7}


def test_first_stop_respects_min_exit_and_falls_back_to_the_last_exit():
    may_stop = np.array([
        [True, True, False, False],   # exit 1 is too early, so exit 2
        [False, False, True, True],   # exit 3
        [False, False, False, False],  # never marked: last exit
        [True, False, False, False],  # only exit 1 marked: last exit
    ])
    assert first_stop(may_stop).tolist() == [2, 3, 4, 4]
    assert first_stop(may_stop, min_exit=1).tolist() == [1, 3, 4, 1]
    with pytest.raises(ValueError):
        first_stop(may_stop, min_exit=5)


def test_confidence_rule_on_hand_written_probabilities():
    probabilities = np.array([
        [[0.95, 0.05], [0.90, 0.10], [0.60, 0.40]],  # confident at exit 1 (too early), 0.90 at exit 2
        [[0.60, 0.40], [0.70, 0.30], [0.55, 0.45]],  # never reaches 0.8
        [[0.50, 0.50], [0.10, 0.90], [0.05, 0.95]],  # reaches 0.9 at exit 2 (class 1)
    ])
    assert confidence_exits(probabilities, 0.8).tolist() == [2, 3, 2]
    assert confidence_exits(probabilities, 0.95).tolist() == [3, 3, 3]
    assert predictions_at(probabilities, np.array([2, 3, 2])).tolist() == [0, 0, 1]
    assert never_stop(3, 3).tolist() == [3, 3, 3]
    assert fixed_exit(3, 1).tolist() == [1, 1, 1]


def _from_classes(classes, confidences):
    """Two-class probabilities with the given predicted class and top probability at each exit."""
    classes, confidences = np.array(classes), np.array(confidences, dtype=float)
    top_is_0 = classes == 0
    p0 = np.where(top_is_0, confidences, 1 - confidences)
    return np.stack([p0, 1 - p0], axis=-1)


# Predicted classes and confidences for four images over five exits.
CLASSES = [
    [0, 0, 0, 0, 0],  # agrees from the start
    [0, 1, 1, 0, 0],  # changes at exits 2 and 4
    [1, 0, 1, 0, 1],  # changes at every exit
    [0, 0, 1, 1, 1],  # one change, at exit 3
]
CONFIDENCES = [
    [0.60, 0.70, 0.95, 0.96, 0.97],
    [0.90, 0.95, 0.60, 0.97, 0.99],
    [0.99, 0.99, 0.99, 0.99, 0.99],
    [0.55, 0.92, 0.80, 0.93, 0.94],
]


def test_unchanged_transitions_counts_runs_of_the_same_class():
    probabilities = _from_classes(CLASSES, CONFIDENCES)
    assert unchanged_transitions(probabilities).tolist() == [
        [0, 1, 2, 3, 4],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 2],
    ]


def test_patience_rule_on_hand_written_examples():
    probabilities = _from_classes(CLASSES, CONFIDENCES)
    # p transitions unchanged means p + 1 exits agree; never satisfied: last exit (5).
    assert patience_exits(probabilities, 1).tolist() == [2, 3, 5, 2]
    assert patience_exits(probabilities, 2).tolist() == [3, 5, 5, 5]
    assert patience_exits(probabilities, 3).tolist() == [4, 5, 5, 5]
    assert patience_exits(probabilities, 4).tolist() == [5, 5, 5, 5]
    # Patience 1 could stop at exit 2 even with min_exit 1: exit 1 has no previous exit.
    assert patience_exits(probabilities, 1, min_exit=1).tolist() == [2, 3, 5, 2]
    with pytest.raises(ValueError):
        patience_exits(probabilities, 0)


def test_confidence_agreement_rule_on_hand_written_examples():
    probabilities = _from_classes(CLASSES, CONFIDENCES)
    # Image 1: 0.70 at exit 2 is too low, 0.95 at exit 3 agrees -> 3.
    # Image 2: exit 2 is confident but changed class; exit 3 agrees but 0.60; exit 4 changed; exit 5 -> 5.
    # Image 3: always confident, never agrees -> last exit. Confidence only would stop it at exit 2.
    # Image 4: exit 2 agrees at 0.92 -> 2.
    assert confidence_agreement_exits(probabilities, 0.9).tolist() == [3, 5, 5, 2]
    assert confidence_exits(probabilities, 0.9).tolist() == [3, 2, 2, 2]
    # Threshold 0 leaves agreement alone: the first exit that repeats the previous class.
    assert confidence_agreement_exits(probabilities, 0.0).tolist() == [2, 3, 5, 2]
    assert confidence_agreement_exits(probabilities, 1.01).tolist() == [5, 5, 5, 5]


def test_confidence_stability_rule_on_hand_written_examples():
    probabilities = _from_classes(CLASSES, CONFIDENCES)
    change = largest_probability_change(probabilities)
    assert np.isinf(change[:, 0]).all()
    # Image 1 exit 3: top class 0 moved 0.70 -> 0.95.
    assert change[0, 1:].tolist() == pytest.approx([0.10, 0.25, 0.01, 0.01])
    # Image 4: exit 2 moved 0.37 (too much for 0.1); exit 4 moved 0.13, exit 5 0.01 -> 5.
    assert confidence_stability_exits(probabilities, 0.9, 0.1).tolist() == [4, 5, 5, 5]
    assert confidence_stability_exits(probabilities, 0.9, 0.3).tolist() == [3, 5, 5, 4]
    # Image 3's class flips move the probabilities by 0.98: it stops at exit 2 only if max_change allows that.
    assert confidence_stability_exits(probabilities, 0.9, 0.99).tolist()[2] == 2
    with pytest.raises(ValueError):
        confidence_stability_exits(probabilities, 0.9, -0.1)


def test_beem_reproduces_the_papers_figure_1_example():
    # Bajpai & Hanawal, Fig. 1: weights 0.1, 0.2, ...; confidences 0.65 then 0.88, same class; alpha 0.2.
    probabilities = _from_classes([[0, 0, 0]], [[0.65, 0.88, 0.91]])
    weights = [0.1, 0.2, 0.3]
    assert beem_scores(probabilities, weights)[0].tolist() == pytest.approx([0.065, 0.241, 0.514])
    assert beem_exits(probabilities, weights, 0.2).tolist() == [2]


def test_beem_rule_on_hand_written_examples():
    probabilities = _from_classes(CLASSES, CONFIDENCES)
    weights = [0.5, 0.6, 0.7, 0.8, 0.9]
    scores = beem_scores(probabilities, weights)
    # Image 1 never changes class, so the score keeps growing.
    assert scores[0].tolist() == pytest.approx([0.30, 0.72, 1.385, 2.153, 3.026])
    # Image 2 changes at exits 2 and 4, resetting the score each time.
    assert scores[1].tolist() == pytest.approx([0.45, 0.57, 0.57 + 0.42, 0.776, 0.776 + 0.891])
    # Image 3 changes at every exit: the score is just w * C.
    assert scores[2].tolist() == pytest.approx([0.495, 0.594, 0.693, 0.792, 0.891])
    # Image 4 changes class at exit 3 only.
    assert scores[3].tolist() == pytest.approx([0.275, 0.827, 0.56, 1.304, 2.15])
    assert beem_exits(probabilities, weights, 1.0).tolist() == [3, 5, 5, 4]
    assert beem_exits(probabilities, weights, 0.55).tolist() == [2, 2, 2, 2]
    assert beem_exits(probabilities, weights, 2.0).tolist() == [4, 5, 5, 5]
    # Exit 1 counts toward the score but cannot stop an image.
    assert beem_exits(probabilities, weights, 0.1).tolist() == [2, 2, 2, 2]
    assert beem_exits(probabilities, weights, 10.0).tolist() == [5, 5, 5, 5]
    with pytest.raises(ValueError):
        beem_scores(probabilities, [0.5, 0.6])


def test_stability_with_max_change_one_is_confidence_only():
    outputs = _random_outputs()
    probabilities = outputs.probabilities()
    for q in sweep.CONFIDENCE_THRESHOLDS:
        assert np.array_equal(confidence_stability_exits(probabilities, q, 1.0), confidence_exits(probabilities, q))


def test_new_rules_never_stop_before_exit_2_and_can_reproduce_the_last_exit():
    outputs = _random_outputs()
    probabilities = outputs.probabilities()
    for exits in (patience_exits(probabilities, 1), confidence_agreement_exits(probabilities, 0.5),
                  confidence_stability_exits(probabilities, 0.5, 0.2)):
        assert exits.min() >= 2 and exits.max() <= 10
    assert (patience_exits(probabilities, 9) == 10).all()
    assert (confidence_agreement_exits(probabilities, 1.01) == 10).all()
    assert (confidence_stability_exits(probabilities, 1.01, 1.0) == 10).all()


def _random_outputs(seed=0, images=400):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(images, 10, 10)).astype(np.float32) * np.linspace(0.5, 4, 10)[None, :, None]
    labels = rng.integers(0, 10, images)
    return ExitOutputs(logits, labels, np.arange(images), {"split": "val", "multiply_adds": CNN_COUNTS})


def test_raising_the_threshold_never_lowers_compute():
    outputs = _random_outputs()
    probabilities = outputs.probabilities()
    computes = [score(outputs, confidence_exits(probabilities, q), probabilities)["compute"]
                for q in sweep.CONFIDENCE_THRESHOLDS]
    assert computes == sorted(computes)
    assert all(0.214 < c <= 1.0 for c in computes)  # nothing stops before exit 2 (21.4%)


def test_never_stopping_reproduces_the_last_exit_exactly():
    outputs = _random_outputs()
    result = sweep.run(outputs)
    assert result["never_stop"]["reproduces_last_exit"] is True
    assert result["never_stop"]["compute"] == 1.0
    assert result["never_stop"]["macro_f1"] == result["fixed_exits"][-1]["macro_f1"]
    # A threshold above every probability also never stops early.
    probabilities = outputs.probabilities()
    assert (confidence_exits(probabilities, 1.01) == 10).all()


def test_fixed_exits_pay_only_for_their_own_head():
    outputs = _random_outputs()
    result = sweep.run(outputs)
    fractions = outputs.compute_profile().fractions(all_heads=False)
    assert [row["compute"] for row in result["fixed_exits"]] == pytest.approx(fractions.tolist())


def test_thresholds_reach_very_close_to_one():
    assert sweep.CONFIDENCE_THRESHOLDS[0] == 0.1
    assert max(sweep.CONFIDENCE_THRESHOLDS) == pytest.approx(1 - 1e-7)
    assert list(sweep.CONFIDENCE_THRESHOLDS) == sorted(set(sweep.CONFIDENCE_THRESHOLDS))


def test_rules_on_saved_outputs_match_sequential_inference(tmp_path):
    """Applying the confidence rule to saved logits picks the same exits as running the network."""
    torch.manual_seed(0)
    model = MultiExitCNN().eval()
    x = torch.rand(64, 1, 28, 28)
    with torch.no_grad():
        saved = model(x).numpy()
    probabilities = ExitOutputs(saved, np.zeros(64, dtype=np.int64), np.arange(64), {}).probabilities()
    # The median exit-2 confidence: about half the images stop at exit 2, the rest later.
    threshold = float(np.quantile(probabilities.max(-1)[:, 1], 0.5))
    expected = confidence_exits(probabilities, threshold)
    _, exits = model.predict_sequential(
        x, lambda n, history: history[:, -1].softmax(-1).amax(-1) >= threshold, min_exit=2)
    assert exits.tolist() == expected.tolist()
    assert len(set(expected.tolist())) > 1  # the check covers several different exits


@pytest.mark.parametrize("name", ["patience", "agreement", "stability", "beem"])
def test_new_rules_on_saved_outputs_match_sequential_inference(name):
    """Each new rule picks the same exits from saved logits as when the network runs exit by exit."""
    torch.manual_seed(0)
    model = MultiExitCNN().eval()
    # An untrained network's heads almost never agree, so patience would never stop.
    # Mixing a shared classifier into every head makes neighbouring exits agree on some images.
    with torch.no_grad():
        for k, head in enumerate(model.heads):
            head[4].weight.add_(model.heads[0 if k < 3 else 3][4].weight)
            head[4].bias.zero_()
    x = torch.randn(64, 1, 28, 28) * torch.rand(64, 1, 1, 1) * 3
    with torch.no_grad():
        saved = model(x).numpy()
    probabilities = ExitOutputs(saved, np.zeros(64, dtype=np.int64), np.arange(64), {}).probabilities()
    q = float(np.quantile(probabilities.max(-1)[:, 1:], 0.5))
    delta = float(np.quantile(largest_probability_change(probabilities)[:, 1:], 0.5))

    def agrees(history, p):
        classes = history.argmax(-1)
        return (classes[:, -p - 1:] == classes[:, -1:]).all(-1) if history.shape[1] > p else torch.zeros(
            len(history), dtype=torch.bool)

    weights = np.linspace(0.6, 0.9, 10)
    alpha = float(np.quantile(beem_scores(probabilities, weights)[:, 1:], 0.5))

    def stop(n, history):
        probs = history.softmax(-1)
        if name == "patience":
            return agrees(history, 2)
        if name == "beem":  # recompute the score from scratch over the exits seen so far
            return torch.as_tensor(beem_scores(probs.numpy(), weights[:n])[:, -1] >= alpha)
        confident = probs[:, -1].amax(-1) >= q
        if name == "agreement":
            return confident & agrees(history, 1)
        return confident & ((probs[:, -1] - probs[:, -2]).abs().amax(-1) <= delta)

    expected = {"patience": patience_exits(probabilities, 2),
                "agreement": confidence_agreement_exits(probabilities, q),
                "stability": confidence_stability_exits(probabilities, q, delta),
                "beem": beem_exits(probabilities, weights, alpha)}[name]
    with torch.no_grad():
        _, exits = model.predict_sequential(x, stop, min_exit=2)
    assert exits.tolist() == expected.tolist()
    assert len(set(expected.tolist())) > 1  # the check covers several different exits


def test_sweep_and_logistic_on_the_demo(tmp_path):
    checkpoint = tmp_path / "demo.pt"
    train.main(["--demo", "--epochs", "2", "--device", "cpu", "--out", str(checkpoint)])
    outputs_path = tmp_path / "demo_val_outputs.npz"
    evaluate.main(["--checkpoint", str(checkpoint), "--device", "cpu", "--out", str(outputs_path)])
    logistic_path = tmp_path / "logistic_val_outputs.npz"
    logistic.main(["--demo", "--out", str(logistic_path)])
    sweep.main([str(outputs_path), "--logistic", str(logistic_path), "--inspect", "5"])

    result = json.loads((tmp_path / "demo_val_baselines.json").read_text())
    assert result["never_stop"]["reproduces_last_exit"] is True
    assert len(result["fixed_exits"]) == 10
    assert len(result["confidence_sweep"]) == len(sweep.CONFIDENCE_THRESHOLDS)
    assert len(result["inspection_sample"]) == 5
    lr = result["logistic_regression"]
    assert lr["multiply_adds"] == 7_840 and lr["compute"] == pytest.approx(7_840 / 4_346_080)
    assert lr["accuracy"] > 0.9  # the demo classes are easy to separate
    assert load_exit_outputs(logistic_path).logits.shape == (100, 1, 10)


def test_sweep_refuses_test_outputs(tmp_path):
    outputs = _random_outputs()
    path = tmp_path / "x_test_outputs.npz"
    from exit_outputs import save_exit_outputs
    save_exit_outputs(path, outputs.logits, outputs.labels, outputs.image_indices,
                      {"split": "test", "multiply_adds": CNN_COUNTS})
    with pytest.raises(SystemExit):
        sweep.main([str(path)])
    sweep.main([str(path), "--final-test", "--out", str(tmp_path / "final.json"), "--inspect", "1"])
    assert Path(tmp_path / "final.json").exists()


def test_logistic_regression_starts_from_zeros_and_is_deterministic():
    rng = np.random.default_rng(0)
    x = rng.random((200, 1, 4, 4)).astype(np.float32)
    y = (x.reshape(200, -1)[:, 0] > 0.5).astype(np.int64)
    first = logistic.fit_logistic_regression(x, y, num_classes=2, max_iterations=50)
    second = logistic.fit_logistic_regression(x, y, num_classes=2, max_iterations=50)
    np.testing.assert_array_equal(first[0], second[0])
    predictions = (x.reshape(200, -1) @ first[0] + first[1]).argmax(1)
    assert (predictions == y).mean() > 0.95
