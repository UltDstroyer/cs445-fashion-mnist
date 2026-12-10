import numpy as np
import pytest
import torch

import corrector
import latency
from exit_outputs import softmax
from model import MultiExitCNN
from rules import beem_scores, largest_probability_change
from tune import RULES_BY_NAME


def agreeing_model():
    """An untrained CNN whose heads share part of a classifier, so neighbouring exits often agree."""
    torch.manual_seed(0)
    model = MultiExitCNN().eval()
    with torch.no_grad():
        for k, head in enumerate(model.heads):
            head[4].weight.add_(model.heads[0 if k < 3 else 3][4].weight)
            head[4].bias.zero_()
    return model


@pytest.fixture(scope="module")
def model_and_images():
    model = agreeing_model()
    x = torch.randn(64, 1, 28, 28) * torch.rand(64, 1, 1, 1) * 3
    with torch.no_grad():
        probabilities = softmax(model(x).numpy())
    return model, x, probabilities


def settings(probabilities, tmp_path):
    q = float(np.quantile(probabilities.max(-1)[:, 1:], 0.5))
    delta = float(np.quantile(largest_probability_change(probabilities)[:, 1:], 0.5))
    weights = list(np.linspace(0.6, 0.9, 10))
    alpha = float(np.quantile(beem_scores(probabilities, weights)[:, 1:], 0.5))
    path = tmp_path / "correctors.npz"
    rng = np.random.default_rng(0)  # random correctors give varied scores, so several exits are used
    random_weights = {m: {"w1": rng.normal(size=(128, 5 * m)), "b1": rng.normal(size=128),
                          "w2": rng.normal(size=(1, 128)) / 10, "b2": np.zeros(1)}
                      for m in corrector.corrector_exits_range(10)}
    corrector.save_correctors(path, random_weights, {"multiply_adds": corrector.multiply_adds(10)})
    scores = corrector.corrector_scores(probabilities, corrector.load_correctors(str(path))[0])
    return {
        "confidence": {"threshold": q},
        "agreement": {"threshold": q},
        "stability": {"threshold": q, "max_change": delta},
        "patience": {"patience": 2},
        "beem": {"alpha": alpha, "weights": weights},
        "corrector": {"threshold": float(np.quantile(scores[:, 1:-1], 0.5)), "correctors": str(path)},
    }


@pytest.mark.parametrize("name", ["confidence", "agreement", "stability", "patience", "beem", "corrector"])
def test_sequential_stop_matches_the_rule_on_saved_logits(name, model_and_images, tmp_path):
    model, x, probabilities = model_and_images
    setting = settings(probabilities, tmp_path)[name]
    expected = RULES_BY_NAME[name].exits(probabilities, setting)
    _, exits = model.predict_sequential(x, latency.make_stop(name, setting), min_exit=2)
    assert exits.tolist() == expected.tolist()
    assert len(set(expected.tolist())) > 1  # several different exits are covered


def test_one_image_runner_matches_the_rule(model_and_images, tmp_path):
    model, x, probabilities = model_and_images
    setting = settings(probabilities, tmp_path)["confidence"]
    run = latency.runner(model, "confidence", setting)
    assert [run(x[i:i + 1]) for i in range(len(x))] == RULES_BY_NAME["confidence"].exits(probabilities, setting).tolist()


@pytest.mark.parametrize("k", [1, 4, 10])
def test_fixed_exit_runs_only_its_own_head(k, model_and_images):
    model, x, _ = model_and_images
    with torch.no_grad():
        expected = model(x)[:, k - 1]
    torch.testing.assert_close(latency.fixed_forward(model, x, k), expected)
    assert latency.runner(model, "fixed", {"exit": k})(x[:1]) == k
    assert latency.runner(model, "never", {})(x[:1]) == 10


def test_budget_latency_mixes_the_two_settings_and_summary_counts_mismatches():
    def row(ms, mismatched=0):
        return {"ms_per_image": ms, "exit_check": {"images": 10, "match_cpu_logits": 10 - mismatched,
                                                   "match_saved_test_logits": 10}}
    seed = {"settings": {"full": {"ms_per_image": [1.2, 1.2]}, "never": {"ms_per_image": [1.5, 1.5]},
                         "fixed:10": row([1.0, 1.0]), "x": row([0.5, 0.5], 1)},
            "budgets": {"confidence": {"0.6": {"weight": 0.25, "ms_per_image": [0.5, 0.7]}}}}
    summary = latency.summarize({"per_seed": {"0": seed, "1": seed}})
    r = summary["rules"]["confidence"]["0.6"]
    assert r["ms_mean"] == pytest.approx(0.6)
    assert r["share_of_fixed_exit_10"] == pytest.approx(0.6)
    assert r["share_of_never_stop"] == pytest.approx(0.4)
    assert r["ms_sd_across_seeds"] == 0
    assert summary["exit_check"]["mismatch_cpu_logits"] == 2
