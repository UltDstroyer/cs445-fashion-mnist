import json

import numpy as np
import pytest

import tune
from exit_outputs import ExitOutputs, save_exit_outputs

CNN_COUNTS = {"stem": 28_224, "blocks": [451_584] * 3 + [250_880] + [451_584] * 6, "heads": [160] * 3 + [320] * 7}


def _points(computes, f1s):
    return [{"setting": {"k": i}, "compute": c, "macro_f1": f, "accuracy": f + 0.01}
            for i, (c, f) in enumerate(zip(computes, f1s))]


POINTS = _points([0.2, 0.5, 0.7, 1.0], [0.80, 0.85, 0.90, 0.91])


def test_operating_point_interpolates_between_grid_neighbours():
    point = tune.operating_point(POINTS, 0.6)
    assert point["lower"]["setting"] == {"k": 1} and point["upper"]["setting"] == {"k": 2}
    assert point["weight"] == pytest.approx(0.5)
    assert point["compute"] == pytest.approx(0.6)
    assert point["macro_f1"] == pytest.approx(0.875)
    assert point["accuracy"] == pytest.approx(0.885)


def test_operating_point_uses_a_setting_that_lands_on_the_budget():
    for budget, k in ((0.5, 1), (0.7, 2), (0.2, 0), (1.0, 3)):
        point = tune.operating_point(POINTS, budget)
        assert point["weight"] == 0.0 and point["lower"] == point["upper"]
        assert point["lower"]["setting"] == {"k": k}


def test_operating_point_keeps_the_best_curve():
    low = [{**p, "curve": 0} for p in _points([0.2, 0.5, 0.7], [0.80, 0.84, 0.88])]
    high = [{**p, "curve": 1} for p in _points([0.3, 0.55, 0.65], [0.82, 0.87, 0.89])]
    point = tune.operating_point(low + high, 0.6)
    assert point["lower"]["compute"] == 0.55 and point["upper"]["compute"] == 0.65
    assert point["macro_f1"] == pytest.approx(0.88)
    with pytest.raises(ValueError):
        tune.operating_point(_points([0.5, 0.4], [0.8, 0.8]), 0.45)


def test_operating_point_marks_unreachable_budgets():
    point = tune.operating_point(POINTS, 0.1)
    assert point == {"reachable": False, "budget": 0.1, "compute_range": [0.2, 1.0]}
    assert tune.operating_point(POINTS, 1.0)["reachable"]


def _random_outputs(seed=0, images=300):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 10, images)
    # Later exits are more often right and more confident, as in a trained network.
    logits = rng.normal(size=(images, 10, 10)).astype(np.float32)
    logits[np.arange(images), :, labels] += np.linspace(0.5, 4, 10)[None, :]
    return ExitOutputs(logits, labels, np.arange(images),
                       {"split": "val", "multiply_adds": CNN_COUNTS, "training_config": {"seed": seed}})


def test_grids_cover_the_planned_settings():
    assert tune.THRESHOLDS[0] == 0.1 and tune.THRESHOLDS[-1] == pytest.approx(1 - 1e-7)
    assert list(tune.THRESHOLDS) == sorted(set(tune.THRESHOLDS))
    assert 1.0 in tune.MAX_CHANGES  # stability with max_change 1 is confidence only
    outputs = _random_outputs()
    assert [s["patience"] for s in tune.RULES_BY_NAME["patience"].curves(outputs)[0]] == list(range(1, 10))
    stability = tune.RULES_BY_NAME["stability"].curves(outputs)
    assert len(stability) == len(tune.MAX_CHANGES)
    assert all([s["threshold"] for s in curve] == list(tune.THRESHOLDS) for curve in stability)


def test_stability_never_loses_to_confidence_on_the_tuning_data():
    result = tune.tune(_random_outputs())
    for b in map(str, tune.BUDGETS):
        conf, stab = result["confidence"]["budgets"][b], result["stability"]["budgets"][b]
        assert conf["reachable"] and stab["reachable"]
        assert stab["macro_f1"] >= conf["macro_f1"] - 1e-12


def test_recorded_settings_reproduce_the_tuning_numbers():
    outputs = _random_outputs()
    result = tune.tune(outputs)
    recorded = {name: rule["budgets"] for name, rule in result.items()}
    applied = tune.apply_recorded(outputs, recorded)
    assert applied == recorded  # same outputs, same settings: identical numbers


def test_recorded_settings_on_other_outputs_change_compute_but_not_settings():
    recorded = {n: r["budgets"] for n, r in tune.tune(_random_outputs(0)).items()}
    applied = tune.apply_recorded(_random_outputs(1), recorded)
    point, again = recorded["confidence"]["0.6"], applied["confidence"]["0.6"]
    assert again["lower"]["setting"] == point["lower"]["setting"] and again["weight"] == point["weight"]
    assert 0.3 < again["compute"] < 0.9  # near the budget, but not tuned to hit it


def test_summary_applies_the_plans_definition_of_helps():
    def seed(conf, other):
        return {name: {"budgets": {"0.6": {"reachable": True, "macro_f1": other if name == "agreement" else conf,
                                            "accuracy": 0.9}}} for name in tune.RULES_BY_NAME}
    clear_gain = tune.summarize({"0": seed(0.90, 0.91), "1": seed(0.90, 0.912), "2": seed(0.90, 0.909)}, [0.6])
    assert clear_gain["agreement"]["0.6"]["helps"] is True
    assert clear_gain["confidence"]["0.6"]["helps"] is False
    noisy = tune.summarize({"0": seed(0.90, 0.92), "1": seed(0.90, 0.89), "2": seed(0.90, 0.902)}, [0.6])
    assert noisy["agreement"]["0.6"]["helps"] is False  # mean gain smaller than its SD
    rounding = tune.summarize({"0": seed(0.9, 0.9 + 1e-15), "1": seed(0.9, 0.9 + 2e-15)}, [0.6])
    assert rounding["agreement"]["0.6"]["helps"] is False  # rounding noise is not a gain


def test_main_writes_results_and_refuses_test_outputs(tmp_path):
    paths = []
    for s in (0, 1):
        o = _random_outputs(s)
        paths.append(tmp_path / f"seed{s}_val_outputs.npz")
        save_exit_outputs(paths[-1], o.logits, o.labels, o.image_indices, o.metadata)
    out = tmp_path / "tuning.json"
    tune.main([*map(str, paths), "--out", str(out)])
    result = json.loads(out.read_text())
    assert set(result["per_seed"]) == {"0", "1"}
    assert set(result["summary"]) == set(tune.RULES_BY_NAME) - {"corrector"}  # no correctors given

    o = _random_outputs(2)
    test_path = tmp_path / "x_test_outputs.npz"
    save_exit_outputs(test_path, o.logits, o.labels, o.image_indices, {**o.metadata, "split": "test"})
    with pytest.raises(SystemExit):
        tune.main([str(test_path), "--out", str(tmp_path / "bad.json")])


def test_beem_weights_come_from_the_tuning_outputs_and_travel_with_the_settings():
    tuning, other = _random_outputs(0), _random_outputs(1)
    weights = tune.exit_accuracies(tuning)
    accuracy = (tuning.logits.argmax(-1) == tuning.labels[:, None]).mean(0)
    assert weights == pytest.approx(accuracy.tolist())
    assert weights != pytest.approx(tune.exit_accuracies(other))
    recorded = {"beem": tune.tune(tuning)["beem"]["budgets"]}
    point = recorded["beem"]["0.6"]
    assert point["lower"]["setting"]["weights"] == weights
    applied = tune.apply_recorded(other, recorded)["beem"]["0.6"]
    assert applied["lower"]["setting"]["weights"] == weights  # validation weights, not recomputed on other outputs
    assert tune.ALPHAS[-1] >= 10 * max(weights)  # the grid reaches "never stop early"
