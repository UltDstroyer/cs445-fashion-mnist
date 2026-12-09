import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import boosted_exit_router as boost
import margin_exit_study as margin
from exit_outputs import ExitOutputs
from model import MultiExitCNN
from router import file_sha256


def test_zero_margin_chooses_the_best_error_with_earliest_ties():
    errors=np.array([[.04,.02,.01,.03],[.01,.01,.01,.01],[.2,.1,.3,.4]])
    costs=np.array([.2,.4,.6,1.])
    actual=boost.exits_from_errors(errors,costs,{'margin':0})
    np.testing.assert_array_equal(actual,boost.exits_from_errors(errors,costs,{'penalty':0}))
    assert actual.tolist()==[6,2,4]


def test_margin_is_inclusive_and_chooses_earliest_near_best_not_first_local_improvement():
    errors=np.array([[.25,.125,0.,.5]])
    costs=np.array([.2,.4,.6,1.])
    assert boost.exits_from_errors(errors,costs,{'margin':.125}).tolist()==[4]
    assert boost.exits_from_errors(errors,costs,{'margin':.25}).tolist()==[2]
    assert boost.exits_from_errors(errors,costs,{'margin':0}).tolist()==[6]


def test_increasing_margin_can_only_stop_earlier_and_preserves_error_estimates():
    errors=np.random.default_rng(31).random((128,4))
    original=errors.copy()
    costs=np.array([.2,.4,.6,1.])
    previous=np.full(len(errors),10)
    for epsilon in margin.MARGINS:
        chosen=boost.exits_from_errors(errors,costs,{'margin':epsilon})
        assert np.all(chosen<=previous)
        previous=chosen
    assert np.all(previous==2)
    np.testing.assert_array_equal(errors,original)


@pytest.mark.parametrize('value',[-.1,float('inf'),float('nan')])
def test_invalid_margin_is_rejected(value):
    with pytest.raises(ValueError):
        boost.exits_from_errors(np.zeros((2,4)),np.ones(4),{'margin':value})


def test_ambiguous_rule_and_malformed_estimates_are_rejected():
    with pytest.raises(ValueError):
        boost.exits_from_errors(np.zeros((2,4)),np.ones(4),{'margin':.1,'penalty':.1})
    with pytest.raises(ValueError):
        boost.exits_from_errors(np.zeros((2,3)),np.ones(4),{'margin':.1})
    with pytest.raises(ValueError):
        boost.exits_from_errors(np.full((2,4),np.nan),np.ones(4),{'margin':.1})


def test_ceiling_selects_a_real_policy_without_filling_the_budget():
    points=[{'setting':{'margin':.01},'compute':.3,'macro_f1':.9},
            {'setting':{'margin':0},'compute':.8,'macro_f1':.92}]
    selected=margin.select_ceiling(points,.6)
    assert selected['tuning']['compute']==.3
    assert selected['operating']['weight']==0
    assert selected['operating']['lower']==selected['operating']['upper']=={'margin':.01}
    assert 'force' not in selected['setting']
    with pytest.raises(ValueError):
        margin.select_ceiling(points,.2)


def test_f1_ties_favour_less_compute():
    points=[{'setting':{'margin':0},'compute':.6,'macro_f1':.9},
            {'setting':{'margin':.01},'compute':.4,'macro_f1':.9}]
    assert margin.select_ceiling(points,.6)['setting']=={'margin':.01}


def test_deterministic_margin_policy_is_independent_of_mixture_coins():
    errors=np.random.default_rng(2).random((100,4))
    policy=margin.deterministic_policy({'margin':.05})
    costs=np.array([.2,.4,.6,1.])
    expected=boost.exits_from_errors(errors,costs,{'margin':.05})
    for seed in [0,1,19]:
        actual=boost.mixed_exits(errors,costs,policy,np.arange(100),seed)
        np.testing.assert_array_equal(actual,expected)


def test_actual_margin_inference_reuses_prefix_and_evaluates_selector_once(monkeypatch):
    torch.manual_seed(14)
    backbone=MultiExitCNN().eval()
    images=torch.rand(8,1,28,28)
    with torch.no_grad():
        reference=backbone(images)[:,3]
    bundle={'initial':[.09,.035,.01,.04],'lr':.1,'trees':[]}
    calls=[]
    original=boost.boosted_errors
    monkeypatch.setattr(boost,'boosted_errors',lambda b,x:(calls.append(len(x)) or original(b,x)))
    monkeypatch.setattr(backbone,'forward',lambda *args:pytest.fail('complete pass during early exit'))
    head_calls={}
    hooks=[head.register_forward_hook(lambda m,args,out,k=k:head_calls.update({k:len(out)}))
           for k,head in enumerate(backbone.heads,1)]
    try:
        actual,chosen,_=boost.execute_boosted(backbone,bundle,images,np.array([.2,.4,.6,1.]),
                                              margin.deterministic_policy({'margin':.03}),np.zeros(8))
    finally:
        for h in hooks:h.remove()
    assert calls==[8] and chosen.tolist()==[4]*8 and head_calls=={2:8,4:8}
    torch.testing.assert_close(actual,reference,rtol=1e-5,atol=1e-6)


def test_tuning_requests_only_tune_partition_and_seals_policy_files(tmp_path,monkeypatch):
    study,boost_root,out=tmp_path/'study',tmp_path/'boost',tmp_path/'out'
    study.mkdir();boost_root.mkdir()
    for p in [study/'protocol.json',study/'selection_manifest.json',boost_root/'selection_manifest.json']:
        p.write_text('{}')
    checkpoint,model_path=study/'backbone.pt',boost_root/'model.json'
    checkpoint.write_bytes(b'test checkpoint');model_path.write_text('{}')
    protocol={'seeds':[0],'budgets':[.4,.6,.8]}
    counts={'stem':28224,'blocks':[451584]*3+[250880]+[451584]*6,'heads':[160]*3+[320]*7}
    labels=np.arange(20)%10
    logits=np.random.default_rng(3).normal(size=(20,10,10)).astype(np.float32)
    outputs=ExitOutputs(logits,labels,np.arange(20),{'multiply_adds':counts,'selector_macs':400})
    errors=np.random.default_rng(4).random((20,4))
    def inputs(args,seed,role):
        assert role=='tune'  # requesting reporting labels during tuning fails
        return protocol,outputs,errors,np.array([.22,.38,.59,1.]),{},checkpoint,model_path
    monkeypatch.setattr(margin,'check_manifests',lambda args:None)
    monkeypatch.setattr(margin,'load_protocol',lambda root:protocol)
    monkeypatch.setattr(margin,'seed_inputs',inputs)
    args=SimpleNamespace(study_root=study,boost_root=boost_root,out_dir=out,stage='deeper_100')
    margin.tune_policies(args)
    manifest=json.loads((out/'selection_manifest.json').read_text())
    for relative,digest in manifest['files'].items():
        assert file_sha256(out/relative)==digest
    selected=json.loads((out/'seed0/margin_selection.json').read_text())
    assert selected['model_sha256']==file_sha256(model_path)
    assert all(p['weight']==0 and p['lower']==p['upper'] for p in selected['policies'].values())


def test_prediction_refuses_margin_policy_for_another_predictor(tmp_path,monkeypatch):
    checkpoint=tmp_path/'backbone.pt';checkpoint.write_bytes(b'not loaded')
    model=tmp_path/'model.json';model.write_text(json.dumps({'backbone_hash':file_sha256(checkpoint)}))
    selection=tmp_path/'selection.json';selection.write_text(json.dumps({'model_sha256':'wrong'}))
    monkeypatch.setattr(torch,'load',lambda *a,**kw:pytest.fail('loaded weights before checking policy hash'))
    with pytest.raises(ValueError,match='different exit-selector'):
        boost.predict_images(SimpleNamespace(model=model,selection=selection,backbone=checkpoint))
