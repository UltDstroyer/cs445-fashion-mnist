import json

import numpy as np
import pytest
import torch

import router
import train
from exit_outputs import ComputeProfile, ExitOutputs
from model import MultiExitCNN


def test_partitions_are_stratified_disjoint_and_reproducible():
    labels = np.repeat(np.arange(10), 600)
    partitions = router.partition_validation(labels)
    assert [len(p) for p in partitions] == [3000, 1500, 1500]
    for p, again in zip(partitions, router.partition_validation(labels)):
        np.testing.assert_array_equal(p, again)
        assert np.bincount(labels[p]).tolist() == [len(p) // 10] * 10
    np.testing.assert_array_equal(np.sort(np.concatenate(partitions)), np.arange(6000))
    with pytest.raises(ValueError):
        router.partition_validation(np.array([0, 0, 1, 1]))


def test_choose_exits_can_prefer_an_earlier_correct_exit_to_a_worse_later_one():
    correctness = np.array([[0.99, 0.70, 0.80], [0.10, 0.90, 0.99]])
    costs = np.array([0.2, 0.5, 1.0])
    assert router.choose_exits(correctness, costs, 0).tolist() == [2, 4]
    assert router.choose_exits(correctness, costs, 0.5).tolist() == [2, 3]
    assert router.choose_exits(correctness, costs, 100).tolist() == [2, 2]
    assert router.choose_exits(np.ones((1, 3)), costs, 0).tolist() == [2]
    with pytest.raises(ValueError):
        router.choose_exits(correctness, costs, float("nan"))


def test_costs_include_probe_and_router_but_skip_unneeded_heads():
    profile = ComputeProfile(10, (100, 100, 100, 100), (2, 3, 4, 5))
    net = router.ExitRouter(2, num_exits=4, hidden=2)
    assert net.multiply_adds == 2 * 2 + 2 * 3
    np.testing.assert_allclose(router.exit_costs(profile, net) * profile.full,
                               [10 + 200 + 3 + 10, 10 + 300 + 4 + 3 + 10, 10 + 400 + 5 + 3 + 10])
    stem_net = router.ExitRouter(2, num_exits=4, probe_exit=0, hidden=2)
    np.testing.assert_allclose(router.exit_costs(profile, stem_net) * profile.full,
                               [10 + 200 + 3 + 10, 10 + 300 + 4 + 10, 10 + 400 + 5 + 10])


@pytest.mark.parametrize("probe", [0, 2])
def test_future_blocks_cannot_change_router_features(probe):
    torch.manual_seed(4)
    model = MultiExitCNN().eval()
    images = np.random.default_rng(1).random((5, 1, 28, 28), dtype=np.float32)
    before, logits = router.collect_router_data(model, images, probe)
    with torch.no_grad():
        model.blocks[3].conv.weight.fill_(0.3)
        model.heads[-1][-1].bias.add_(10)
    after, changed = router.collect_router_data(model, images, probe)
    np.testing.assert_array_equal(before, after)
    assert not np.array_equal(logits[:, -1], changed[:, -1])


@pytest.mark.parametrize("probe", [0, 2])
def test_real_inference_uses_one_prefix_and_only_chosen_heads(probe, monkeypatch):
    torch.manual_seed(8)
    model = MultiExitCNN().eval()
    x = torch.rand(3, 1, 28, 28)
    with torch.no_grad():
        reference = model(x)[torch.arange(3), torch.tensor([1, 3, 5])]
    # The backbone's complete forward must never be called during routing.
    monkeypatch.setattr(model, "forward", lambda *args: pytest.fail("complete forward during routing"))
    net = router.ExitRouter(256 + (10 if probe else 0), probe_exit=probe).eval()
    requested = torch.full((3, 9), -20.0)
    requested[torch.arange(3), torch.tensor([0, 2, 4])] = 20.0
    calls = []
    monkeypatch.setattr(net, "forward", lambda features: (calls.append(len(features)) or requested))
    blocks, heads, stem = {}, {}, []
    hooks = [model.stem.register_forward_hook(lambda m, args, out: stem.append(len(out)))]
    for i, block in enumerate(model.blocks, 1):
        hooks.append(block.register_forward_hook(lambda m, args, out, i=i: blocks.update({i: len(out)})))
    for i, head in enumerate(model.heads, 1):
        hooks.append(head.register_forward_hook(lambda m, args, out, i=i: heads.update({i: len(out)})))
    try:
        logits, exits = router.predict_routed(model, net, x, np.linspace(.2, 1, 9), 0)
    finally:
        for h in hooks:
            h.remove()
    assert exits.tolist() == [2, 4, 6]
    torch.testing.assert_close(logits, reference, rtol=1e-5, atol=1e-6)
    assert stem == [3] and calls == [3]
    assert blocks == {1: 3, 2: 3, 3: 2, 4: 2, 5: 1, 6: 1}
    assert heads == {2: 3 if probe else 1, 4: 1, 6: 1}


def test_router_learns_input_dependent_correctness_and_ignores_late_regression():
    features = np.repeat(np.array([[-1, 0], [1, 0]], dtype=np.float32), 32, axis=0)
    logits = np.zeros((64, 4, 2), dtype=np.float32)
    logits[:, :, 1] = 5  # wrong by default, including last exit
    logits[:32, 1, :] = [5, 0]  # first group is right at exit 2
    logits[32:, 2, :] = [5, 0]  # second group needs exit 3
    labels = np.zeros(64, dtype=np.int64)
    fitted, loss = router.fit_router(features, logits, labels, epochs=50, lr=.03, hidden=8, seed=1)
    with torch.no_grad():
        probabilities = fitted(torch.from_numpy(features)).sigmoid().numpy()
    chosen = router.choose_exits(probabilities, np.array([.2, .5, 1]), .1)
    assert chosen.tolist() == [2] * 32 + [3] * 32
    assert loss[-1] < loss[0] / 5
    assert fitted.scale[1] > 0  # constant features have a finite normalization


def test_policy_selection_respects_budget_and_keeps_real_metrics():
    points = [{"compute": .3, "macro_f1": .8, "accuracy": .81, "setting": {"penalty": 1}},
              {"compute": .5, "macro_f1": .9, "accuracy": .91, "setting": {"penalty": 0}}]
    selected = router.select_under_budget(points, .4)
    assert selected["macro_f1"] == .8 and selected["compute"] == .3
    assert selected["setting"] == {"penalty": 1}
    assert router.select_under_budget(points, .1)["reachable"] is False


def test_report_labels_do_not_affect_tuned_settings(monkeypatch):
    rng = np.random.default_rng(5)
    logits = rng.normal(size=(40, 4, 3)).astype(np.float32)
    labels = rng.integers(0, 3, 40)
    outputs = ExitOutputs(logits, labels.copy(), np.arange(40),
                          {"split": "val", "multiply_adds": {"stem": 5, "blocks": [20] * 4, "heads": [2] * 4}})
    correctness = rng.random((40, 3))
    monkeypatch.setattr(router, "PENALTIES", (0, .2, 1, 100))
    tune, report = np.arange(20), np.arange(20, 40)
    first = router.compare_policies(outputs, correctness, np.array([.25, .5, 1]), 2, tune, report)
    outputs.labels[report] = (outputs.labels[report] + 1) % 3
    second = router.compare_policies(outputs, correctness, np.array([.25, .5, 1]), 2, tune, report)
    for b in first["budgets"]:
        for name in ("router", "confidence", "fixed"):
            a, c = first["budgets"][b][name], second["budgets"][b][name]
            assert a.get("setting") == c.get("setting")
            assert a.get("tuning") == c.get("tuning")


def test_train_save_predict_and_hash_guard(tmp_path):
    backbone = tmp_path / "backbone.pt"
    train.main(["--demo", "--epochs", "1", "--device", "cpu", "--threads", "2", "--out", str(backbone)])
    out_dir = tmp_path / "experiment"
    result = router.main(["train", "--checkpoints", str(backbone), "--epochs", "2", "--out-dir", str(out_dir)])
    bundle = torch.load(out_dir / "seed0/router.pt", weights_only=True)
    report = json.loads((out_dir / "seed0/report.json").read_text())
    assert result["split"] == "validation only"
    partitions = bundle["partitions"]
    assert [len(partitions[n]) for n in ("fit", "tune", "report")] == [50, 20, 30]
    assert len(set(sum(partitions.values(), []))) == 100
    assert all(x["exits_and_predictions_match"] for x in report["inference_check"].values())
    # Inference has only new images, the trained router and its original backbone.
    images_path, predictions = tmp_path / "images.npy", tmp_path / "predictions.json"
    np.save(images_path, np.random.default_rng(0).random((7, 1, 28, 28), dtype=np.float32))
    router.main(["predict", "--router", str(out_dir / "seed0/router.pt"), "--images", str(images_path),
                 "--out", str(predictions), "--device", "cpu"])
    predicted = json.loads(predictions.read_text())
    assert len(predicted["exits"]) == 7 and all(2 <= k <= 10 for k in predicted["exits"])
    assert len(predicted["predictions"]) == 7
    with pytest.raises(SystemExit):
        router.main(["train", "--checkpoints", str(backbone), "--epochs", "2", "--out-dir", str(out_dir)])
    backbone.write_bytes(b"changed checkpoint")
    with pytest.raises(SystemExit):
        router.main(["predict", "--router", str(out_dir / "seed0/router.pt"), "--images", str(images_path),
                     "--out", str(tmp_path / "new.json")])
