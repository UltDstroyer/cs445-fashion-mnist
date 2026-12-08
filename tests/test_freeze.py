import json

import numpy as np
import pytest

import corrector
import final
import freeze
import tune
from exit_outputs import save_exit_outputs

CNN_COUNTS = {"stem": 28_224, "blocks": [451_584] * 3 + [250_880] + [451_584] * 6, "heads": [160] * 3 + [320] * 7}


def _save(path, seed, split, checkpoint, images=300):
    rng = np.random.default_rng(seed + (100 if split == "test" else 0))
    labels = np.repeat(np.arange(10), images // 10)
    logits = rng.normal(size=(images, 10, 10)).astype(np.float32)
    logits[np.arange(images), :, labels] += np.linspace(0.5, 4, 10)[None, :]
    save_exit_outputs(path, logits, labels, np.arange(images), {
        "split": split, "multiply_adds": CNN_COUNTS, "training_config": {"seed": seed}, "checkpoint": str(checkpoint)})
    return path


@pytest.fixture
def frozen(tmp_path):
    checkpoints, val = [], []
    for s in (0, 1):
        checkpoints.append(tmp_path / f"cnn_final_seed{s}.pt")
        checkpoints[-1].write_bytes(b"weights %d" % s)
        val.append(_save(tmp_path / f"cnn_final_seed{s}_val_outputs.npz", s, "val", checkpoints[-1]))
    corrector.main([*map(str, val), "--out-dir", str(tmp_path / "correctors")])
    tuning = tmp_path / "tuning_val.json"
    tune.main([*map(str, val), "--out", str(tuning), "--correctors", str(tmp_path / "correctors")])
    out = tmp_path / "frozen"
    freeze.main(["--tuning", str(tuning), "--checkpoints", *map(str, checkpoints), "--out", str(out)])
    return tmp_path, out, tuning


def test_freeze_copies_settings_correctors_and_checkpoints(frozen):
    tmp_path, out, tuning = frozen
    settings = json.loads((out / "settings.json").read_text())
    assert set(settings["per_seed"]) == {"0", "1"}
    assert set(settings["per_seed"]["0"]) == set(tune.RULES_BY_NAME)
    assert settings["per_seed"]["0"]["corrector"]["tuned_on_images"] == 150
    point = settings["per_seed"]["0"]["corrector"]["budgets"]["0.6"]
    assert point["lower"]["setting"]["correctors"] == str(out / "correctors" / "cnn_final_seed0_correctors.npz")
    assert "positive and larger than the standard deviation" in settings["helps"]
    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert len(manifest["files"]) == 5  # settings, two correctors, two checkpoints
    assert all(freeze.sha256(__import__("pathlib").Path(f)) == d for f, d in manifest["files"].items())
    with pytest.raises(SystemExit):  # a freeze is never overwritten
        freeze.main(["--tuning", str(tuning), "--out", str(out)])


def test_final_applies_frozen_settings_to_test_and_runs_once(frozen):
    tmp_path, out, _ = frozen
    test = [_save(tmp_path / f"s{s}_test_outputs.npz", s, "test", out / "checkpoints" / f"cnn_final_seed{s}.pt")
            for s in (0, 1)]
    result_path = tmp_path / "final_test.json"
    with pytest.raises(SystemExit):  # needs the explicit confirmation
        final.main([*map(str, test), "--frozen", str(out), "--out", str(result_path)])
    final.main([*map(str, test), "--confirm-final-test", "--frozen", str(out), "--out", str(result_path)])
    result = json.loads(result_path.read_text())
    assert result["split"] == "test"
    settings = json.loads((out / "settings.json").read_text())
    for name in tune.RULES_BY_NAME:
        applied = result["per_seed"]["0"][name]["budgets"]["0.6"]
        frozen_point = settings["per_seed"]["0"][name]["budgets"]["0.6"]
        assert applied["lower"]["setting"] == frozen_point["lower"]["setting"]  # never retuned
        assert applied["weight"] == frozen_point["weight"]
        assert "compute_mean" in result["summary"][name]["0.6"]
    assert result["summary"]["confidence"]["0.6"]["diff_vs_confidence_mean"] == 0
    with pytest.raises(SystemExit):  # the final evaluation is not rerun
        final.main([*map(str, test), "--confirm-final-test", "--frozen", str(out), "--out", str(result_path)])


def test_final_refuses_changed_freezes_and_outside_checkpoints(frozen):
    tmp_path, out, _ = frozen
    other = tmp_path / "other.pt"
    other.write_bytes(b"x")
    test = [_save(tmp_path / "s0_test_outputs.npz", 0, "test", other),
            _save(tmp_path / "s1_test_outputs.npz", 1, "test", out / "checkpoints" / "cnn_final_seed1.pt")]
    with pytest.raises(SystemExit):
        final.main([*map(str, test), "--confirm-final-test", "--frozen", str(out), "--out", str(tmp_path / "a.json")])
    (out / "checkpoints" / "cnn_final_seed1.pt").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        final.verify_manifest(out)
