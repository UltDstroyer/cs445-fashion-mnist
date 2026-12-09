"""Conformance cases adapted from main's rule, compute and inference tests."""

import json
import os

import numpy as np
import pytest
import torch

import compare_early_exit as compare
from boosted_exit_router import execute_boosted
from development_only import development_only, official_test_path
from exit_outputs import ExitOutputs
from model import MultiExitCNN
from rules import confidence_exits, never_stop

COUNTS = {'stem':28224,'blocks':[451584]*3+[250880]+[451584]*6,'heads':[160]*3+[320]*7}


def constant_threshold(q):
    return {'lower':{'threshold':q},'upper':{'threshold':q},'weight':0}


def toy_outputs():
    classes=np.array([[0,0,1,1],[1,1,0,0],[1,1,1,1],[0,0,0,0]])
    top=np.array([[.6,.7,.85,.95],[.6,.95,.9,.9],[.6,.96,.96,.96],[.6,.96,.96,.96]])
    p0=np.where(classes==0,top,1-top)
    probabilities=np.stack([p0,1-p0],-1)
    outputs=ExitOutputs(np.log(probabilities),np.array([0,0,1,1]),np.arange(4),
                        {'split':'development','multiply_adds':{'stem':5,'blocks':[20]*4,'heads':[2]*4}})
    return outputs,probabilities


def test_main_handwritten_confidence_cases_and_last_exit_fallback():
    probabilities=np.array([[[.95,.05],[.90,.10],[.60,.40]],
                            [[.60,.40],[.70,.30],[.55,.45]],
                            [[.50,.50],[.10,.90],[.05,.95]]])
    for q,expected in [(.8,[2,3,2]),(.95,[3,3,3]),(1.1,[3,3,3])]:
        exits=compare.confidence_from_main(probabilities,constant_threshold(q),np.arange(3),0)
        assert exits.tolist()==expected
        np.testing.assert_array_equal(exits,confidence_exits(probabilities,q))
    assert never_stop(3,3).tolist()==[3]*3


def test_paired_cases_include_overthinking_premature_stopping_and_unavoidable_errors():
    outputs,probabilities=toy_outputs()
    model=np.array([2,4,2,2])
    baseline=compare.confidence_from_main(probabilities,constant_threshold(.9),np.arange(4),0)
    assert baseline.tolist()==[4,2,2,2]
    paired=compare.paired_decisions(outputs,model,baseline)
    assert paired==dict(model_only_correct=2,baseline_only_correct=0,both_correct=1,both_wrong=1,
                        earlier_than_baseline=1,same_exit=2,later_than_baseline=1)
    learned=compare.method_metrics(outputs,model,candidates=[2,4])
    confidence=compare.method_metrics(outputs,baseline)
    assert learned['accuracy']==.75 and confidence['accuracy']==.25
    assert learned['macro_f1']==pytest.approx((.8+2/3)/2)
    assert confidence['macro_f1']==pytest.approx(.2)
    assert confidence['overthinking_errors']==1
    assert confidence['wrong_before_first_correct']==1
    assert confidence['avoidable_errors']==2
    assert learned['avoidable_errors']==0
    assert learned['earliest_correct_common']['eligible_images']==3
    assert learned['earliest_correct_common']['accuracy']==pytest.approx(2/3)
    assert learned['earliest_correct_available']['accuracy']==1
    assert learned['earliest_correct_available']['always_cheapest_accuracy']==pytest.approx(2/3)


def test_all_wrong_examples_are_not_counted_as_successful_exit_predictions():
    outputs,_=toy_outputs()
    outputs.labels=np.ones(4,dtype=np.int64)
    outputs.logits[:,:,0]=2;outputs.logits[:,:,1]=0
    row=compare.method_metrics(outputs,np.full(4,2),candidates=[2,4])
    assert row['accuracy']==0
    assert row['earliest_correct_common']['eligible_images']==0
    assert row['earliest_correct_common']['accuracy'] is None
    assert row['earliest_correct_available']['accuracy'] is None


def test_forced_endpoints_are_excluded_from_cost_aware_choice_accuracy():
    outputs,_=toy_outputs()
    operating={'lower':{'penalty':.1},'upper':{'force':4},'weight':1.0}
    result=compare.cost_aware_choice(outputs,np.full(4,4),[2,4],np.array([.25,1.]),operating,np.arange(4),0)
    assert result['router_decisions']==0 and result['forced_endpoints']==4
    assert result['oracle_accuracy'] is None and result['mean_observed_regret'] is None


def test_cost_aware_choice_uses_actual_penalty_and_reports_the_cheap_reference():
    outputs,_=toy_outputs()
    # Correct exits for examples 0/1/2 are respectively 2/4/2; example 3 has
    # no correct candidate, so choosing 2 avoids wasting computation.
    exits=np.array([2,4,2,2])
    operating={'lower':{'penalty':.1},'upper':{'penalty':.1},'weight':.5}
    result=compare.cost_aware_choice(outputs,exits,[2,4],np.array([.25,1.]),operating,np.arange(4),0)
    assert result['oracle_accuracy']==1 and result['mean_observed_regret']==0
    assert result['always_cheapest_accuracy']==.75


def test_compute_matches_main_plus_only_the_probe_and_selector_work():
    logits=np.zeros((4,10,10),dtype=np.float32)
    outputs=ExitOutputs(logits,np.arange(4),np.arange(4),{'multiply_adds':COUNTS})
    exits=np.array([2,4,6,10])
    result=compare.method_metrics(outputs,exits,candidates=[2,4,6,10],selector_macs=400,probe_heads=[2])
    expected=(outputs.compute_profile().cumulative(all_heads=False)[exits-1]+400+160*(exits!=2)).mean()/4346080
    assert result['compute']==pytest.approx(expected)
    assert compare.method_metrics(outputs,np.full(4,10))['compute']==1
    with pytest.raises(ValueError):
        compare.method_metrics(outputs,np.array([2,3,6,10]),candidates=[2,4,6,10])


def test_main_confidence_cache_matches_actual_mixed_threshold_inference(monkeypatch):
    torch.manual_seed(4)
    model=MultiExitCNN().eval()
    images=torch.rand(48,1,28,28)
    with torch.no_grad():
        full=model(images).numpy()
    probabilities=compare.softmax(full)
    q1,q2=np.quantile(probabilities[:,1].max(-1),[.4,.85])
    operating={'lower':{'threshold':float(q1)},'upper':{'threshold':float(q2)},'weight':.5}
    ids=np.arange(100,148)
    expected=compare.confidence_from_main(probabilities,operating,ids,0)
    assert len(set(expected.tolist()))>1
    monkeypatch.setattr(model,'forward',lambda *args:pytest.fail('repeated full forward'))
    actual,exits=compare.execute_confidence(model,images,operating,ids,0)
    np.testing.assert_array_equal(exits.numpy(),expected)
    np.testing.assert_array_equal(actual.argmax(-1).numpy(),full[np.arange(48),expected-1].argmax(-1))


def test_near_one_thresholds_keep_mains_numpy_rounding_in_actual_inference():
    model=MultiExitCNN().eval()
    with torch.no_grad():
        for head in model.heads:
            head[-1].weight.zero_();head[-1].bias.zero_()
        model.heads[1][-1].bias[0]=20
        images=torch.zeros(2,1,28,28)
        logits=model(images).numpy()
    threshold=.99999999
    # Float32 softmax rounds this confidence to one, but main's saved-output
    # rule computes it in float64 and correctly stays below this threshold.
    assert compare.softmax(logits)[:,1,:].max(-1).max()<threshold
    assert torch.from_numpy(logits[:,1,:]).softmax(-1).max().item()==1
    policy=constant_threshold(threshold)
    expected=compare.confidence_from_main(compare.softmax(logits),policy,np.arange(2),0)
    _,exits=compare.execute_confidence(model,images,policy,np.arange(2),0)
    assert expected.tolist()==[10,10] and exits.tolist()==[10,10]


def test_selector_choices_do_not_depend_on_later_block_or_head_outputs():
    from boosted_exit_router import boosted_errors,exits_from_errors,probability_features
    torch.manual_seed(7)
    model=MultiExitCNN().eval()
    x=torch.rand(32,1,28,28)
    with torch.no_grad():
        before=model(x).numpy()
        threshold=float(np.median(probability_features(before[:,1,:])[:,0]))
        for head in model.heads[2:]:
            head[-1].weight.zero_();head[-1].bias.zero_();head[-1].bias[4]=100
        for block in model.blocks[2:]:
            block.conv.weight.fill_(.2)
        after=model(x).numpy()
    tree={'left':[1,-1,-1],'right':[2,-1,-1],'feature':[0,-2,-2],
          'threshold':[threshold,-2,-2],
          'values':[[0,0,0,0],[.01,.3,.4,.5],[.9,.6,.01,.2]]}
    bundle={'initial':[0,0,0,0],'lr':1.,'trees':[tree]}
    chosen=[]
    for logits in [before,after]:
        errors,_=boosted_errors(bundle,probability_features(logits[:,1,:]))
        chosen.append(exits_from_errors(errors,np.array([.2,.4,.6,1.]),{'penalty':.1}))
    np.testing.assert_array_equal(chosen[0],chosen[1])
    assert len(set(chosen[0]))==2 and not np.array_equal(before[:,5],after[:,5])


def test_selector_forced_to_last_exit_reproduces_final_head():
    torch.manual_seed(8)
    model=MultiExitCNN().eval();x=torch.rand(8,1,28,28)
    with torch.no_grad(): reference=model(x)[:,-1]
    bundle={'initial':[1,1,1,0],'lr':.1,'trees':[]}
    operating={'lower':{'penalty':0},'upper':{'penalty':0},'weight':0}
    actual,exits,_=execute_boosted(model,bundle,x,np.array([.2,.4,.6,1]),operating,np.zeros(8))
    assert exits.tolist()==[10]*8
    torch.testing.assert_close(actual,reference,rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('filename',['t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte.gz','FashionMNIST/processed/test.pt'])
def test_official_test_paths_are_blocked_before_opening_even_if_missing(tmp_path,filename):
    with development_only() as state:
        with pytest.raises(PermissionError):
            (tmp_path/filename).read_bytes()
        assert state['blocked_official_test_accesses']==1


def test_official_test_paths_cannot_be_written_or_renamed(tmp_path):
    ordinary=tmp_path/'safe.bin';ordinary.write_bytes(b'synthetic')
    with development_only():
        with pytest.raises(PermissionError):
            (tmp_path/'t10k-images-idx3-ubyte').write_bytes(b'blocked')
        with pytest.raises(PermissionError):
            os.rename(ordinary,tmp_path/'t10k-labels-idx1-ubyte')
    assert ordinary.read_bytes()==b'synthetic'
    assert not official_test_path(tmp_path/'train-images-idx3-ubyte')


def test_wrong_main_source_pin_is_rejected(tmp_path):
    path=tmp_path/'reference.json'
    path.write_text(json.dumps({'main_commit':'fake','sources':{'rules.py':{'sha256':'0'*64}}}))
    with pytest.raises(ValueError,match='pinned main'):
        compare.verify_main_reference(path)
    assert compare.verify_main_reference()['main_commit']=='630ea314618d15c72aab7ff61063aaa52e224d3b'


def test_development_partition_overlap_and_wrong_reporting_ids_are_rejected():
    protocol={'partitions':{'backbone':list(range(48000)),'fit':list(range(48000,56000)),
                            'tune':list(range(56000,58000)),'report':list(range(58000,60000))}}
    compare.validate_development_ids(protocol,np.arange(58000,60000))
    with pytest.raises(ValueError,match='exactly'):
        compare.validate_development_ids(protocol,np.arange(2000))
    protocol['partitions']['fit'][0]=0
    with pytest.raises(ValueError,match='disjoint'):
        compare.validate_development_ids(protocol,np.arange(58000,60000))
