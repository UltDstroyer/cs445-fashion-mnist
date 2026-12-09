import json
import struct

import numpy as np
import pytest
import torch

from experimental import learned_exit as optional
from model import MultiExitCNN


def test_margin_chooses_earliest_near_best_and_moves_only_earlier():
    errors = np.random.default_rng(2).random((50, 4))
    candidates = [2, 4, 6, 10]
    previous = np.full(50, 10)
    for margin in [0, .01, .1, 1]:
        chosen = optional.choose_exit(errors, margin, candidates)
        assert np.all(chosen <= previous)
        previous = chosen
    assert np.all(previous == 2)
    assert optional.choose_exit(np.array([[.25, .125, 0, .5]]), .125, candidates).tolist() == [4]


@pytest.mark.parametrize('margin', [-.1, float('nan'), float('inf')])
def test_invalid_margin_is_rejected(margin):
    with pytest.raises(ValueError):
        optional.choose_exit(np.zeros((2, 4)), margin, [2, 4, 6, 10])


def test_exported_residual_tree_predicts_all_exit_errors():
    bundle = {'initial': [0, 0, 0, 0], 'lr': 1, 'trees': [
        {'left': [1, -1, -1], 'right': [2, -1, -1], 'feature': [0, -2, -2],
         'threshold': [.5, -2, -2], 'values': [[0, 0, 0, 0], [.1, .2, .3, .4], [.4, .3, .2, .1]]}]}
    errors = optional.predicted_errors(bundle, torch.tensor([[-2., 2.], [2., -2.]]))
    np.testing.assert_array_equal(errors, [[.1, .2, .3, .4], [.4, .3, .2, .1]])


def test_real_routing_reuses_prefix_and_skips_unused_heads(monkeypatch):
    torch.manual_seed(5)
    model = MultiExitCNN().eval()
    images = torch.rand(4, 1, 28, 28)
    with torch.no_grad():
        expected = model(images)[:, 3]
    bundle = {'initial': [.09, .035, .01, .04], 'lr': .1, 'trees': [], 'candidates': [2, 4, 6, 10]}
    calls, heads = [], {}
    original = optional.predicted_errors
    monkeypatch.setattr(optional, 'predicted_errors', lambda b, l: (calls.append(len(l)) or original(b, l)))
    monkeypatch.setattr(model, 'forward', lambda *a: pytest.fail('repeated complete forward'))
    hooks = [head.register_forward_hook(lambda m, a, out, k=k: heads.update({k: len(out)}))
             for k, head in enumerate(model.heads, 1)]
    try:
        logits, exits = optional.predict(model, bundle, images, .03)
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == [4] and heads == {2: 4, 4: 4} and exits.tolist() == [4]*4
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-6)


def test_optional_reader_never_opens_official_test_files(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(optional.Path, 'exists', lambda self: True)
    def read(path):
        opened.append(path.name)
        return bytes(16) if 'images' in path.name else bytes(8)
    monkeypatch.setattr(optional.Path, 'read_bytes', read)
    with pytest.raises(ValueError):
        optional.training_subset(tmp_path, {'training_data_sha256': 'unused'})
    assert opened == ['train-images-idx3-ubyte', 'train-labels-idx1-ubyte']


def test_overlapping_development_partitions_are_rejected(tmp_path, monkeypatch):
    pixels = struct.pack('>IIII', 2051, 60000, 28, 28)
    labels = struct.pack('>II', 2049, 60000)
    monkeypatch.setattr(optional.Path, 'exists', lambda self: True)
    monkeypatch.setattr(optional.Path, 'read_bytes', lambda p: pixels if 'images' in p.name else labels)
    protocol = {'training_data_sha256': optional.hashlib.sha256(pixels + labels).hexdigest(),
                'partitions': {'backbone': [0], 'fit': [0], 'tune': [], 'report': []}}
    with pytest.raises(ValueError, match='disjoint'):
        optional.training_subset(tmp_path, protocol)


def test_wrong_policy_manifest_is_rejected_before_loading_weights(tmp_path, monkeypatch):
    folder = tmp_path/'experiments/early_exit_margin/seed0'
    folder.mkdir(parents=True)
    (folder/'margin_selection.json').write_text('{}')
    (folder.parent/'selection_manifest.json').write_text(json.dumps({'files': {'seed0/margin_selection.json': 'wrong'}}))
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('loaded unmatched weights'))
    with pytest.raises(ValueError, match='selected policy'):
        optional.load_run(tmp_path, 0, .6)
