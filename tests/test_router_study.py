import json
from pathlib import Path

import numpy as np
import pytest
import torch

import router_study as study
import router_study_data as data
from exit_outputs import ComputeProfile
from model import MultiExitCNN


def test_four_partitions_cover_data_and_selector_subset_is_balanced():
    labels = np.repeat(np.arange(10), 60)
    parts = data.study_partitions(labels,480,80,20,20)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(600))
    for name,ids in parts.items():
        np.testing.assert_array_equal(np.bincount(labels[ids]),np.repeat(len(ids)//10,10))
    small = data.small_fit_indices(labels,parts['fit'],30)
    assert len(small)==30 and np.isin(small,parts['fit']).all()
    for a,b in zip(parts.values(),data.study_partitions(labels,480,80,20,20).values()):
        np.testing.assert_array_equal(a,b)


def test_reader_never_opens_test_files(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(Path,'exists',lambda self:True)
    def fake_read(path):
        calls.append(path.name)
        return bytes(16) if 'images' in path.name else bytes(8)
    monkeypatch.setattr(Path,'read_bytes',fake_read)
    with pytest.raises(ValueError):
        data.read_official_training(tmp_path)
    assert calls==['train-images-idx3-ubyte','train-labels-idx1-ubyte']


def test_paired_randomization_is_independent_of_order_and_batching():
    ids=np.arange(2000)
    coins=study.coins_for(ids,4)
    assert np.all((coins>=0)&(coins<1))
    assert .45<float(coins.mean())<.55
    np.testing.assert_array_equal(coins[:500],study.coins_for(ids[:500],4))
    np.testing.assert_array_equal(coins[::-1],study.coins_for(ids[::-1],4))
    assert not np.array_equal(coins,study.coins_for(ids,3))


def test_history_contains_only_prefix_observations():
    torch.manual_seed(1)
    model=MultiExitCNN().eval()
    x=torch.rand(4,1,28,28)
    with torch.no_grad():
        h1=model.blocks[0](model._stem(x))
        h2=model.blocks[1](h1)
        a,b=model.heads[0](h1),model.heads[1](h2)
        base=study.prefix_inputs(h1,h2,a,b,'base')
        before=study.prefix_inputs(h1,h2,a,b,'history')
        model.blocks[3].conv.weight.fill_(10)
        after=study.prefix_inputs(h1,h2,a,b,'history')
    assert base.shape==(4,266) and before.shape==(4,568)
    np.testing.assert_array_equal(before.numpy(),after.numpy())
    assert torch.isfinite(before).all()


def test_costs_charge_both_history_heads_and_policy_conditioning():
    profile=ComputeProfile(10,(100,100,100,100),(2,3,4,5))
    base=study.StudyRouter(2,[2,4],hidden=2)
    history=study.StudyRouter(2,[2,4],features='history',hidden=2)
    policy=study.StudyRouter(2,[2,4],objective='policy',hidden=2)
    np.testing.assert_allclose(study.candidate_costs(profile,base)*profile.full,[10+200+3+8,10+400+5+3+8])
    np.testing.assert_allclose(study.candidate_costs(profile,history)-study.candidate_costs(profile,base),[2/profile.full]*2)
    assert policy.multiply_adds==base.multiply_adds+2


def test_policy_loss_learns_the_cheaper_correct_action_and_penalizes_wrong_exit():
    logits=torch.zeros((1,3),requires_grad=True)
    wrong=torch.tensor([[1.,0.,0.]])
    costs=torch.tensor([.2,.5,1.])
    loss=study.policy_loss(logits,wrong,torch.tensor([.2]),costs,.05)
    loss.backward()
    assert logits.grad[0,0]>0  # gradient descent suppresses the wrong action
    assert logits.grad[0,1]<logits.grad[0,2]  # prefers the cheaper correct one


def test_budget_mixture_has_expected_cost_and_real_prediction_f1():
    points=[dict(setting={'force':2},compute=.2,macro_f1=.5),dict(setting={'force':4},compute=1.,macro_f1=.9)]
    op=study.operating_point(points,.6)
    assert op['weight']==pytest.approx(.5)
    logits=np.array([[[1,0],[1,0],[0,1],[0,1]],[[1,0],[1,0],[0,1],[0,1]]],dtype=np.float32)
    labels=np.array([0,1])
    exits=np.array([2,4])
    actual=study.measure(logits,labels,exits,np.array([.1,.2,.5,1.]))
    assert actual['macro_f1']==1 and actual['compute']==pytest.approx(.6)
    # Interpolating the two policies' F1s would give 1/3 here, not the actual 1.
    assert actual['macro_f1']!=pytest.approx(1/3)


@pytest.mark.parametrize('objective',['bce','policy'])
@pytest.mark.parametrize('features',['base','history'])
def test_executable_mixture_uses_one_router_call_and_only_prefix_or_selected_heads(objective,features,monkeypatch):
    torch.manual_seed(9)
    backbone=MultiExitCNN().eval()
    x=torch.rand(4,1,28,28)
    with torch.no_grad():
        full=backbone(x)
    net=study.StudyRouter(266 if features=='base' else 568,[2,4,6,10],objective=objective,features=features).eval()
    op={'lower':{'force':2},'upper':{'force':6},'weight':.5}
    calls=[]
    head_calls={}
    hooks=[net.register_forward_hook(lambda m,args,out:calls.append(len(out)))]
    for i,head in enumerate(backbone.heads,1):
        hooks.append(head.register_forward_hook(lambda m,args,out,i=i:head_calls.update({i:len(out)})))
    monkeypatch.setattr(backbone,'forward',lambda *args:pytest.fail('full forward during routed inference'))
    try:
        logits,exits=study.execute_routed(backbone,net,x,np.array([.2,.4,.6,1.]),op,np.array([.1,.8,.2,.9]))
    finally:
        for hook in hooks:
            hook.remove()
    assert exits.tolist()==[6,2,6,2]
    torch.testing.assert_close(logits,full[torch.arange(4),exits-1],rtol=1e-5,atol=1e-6)
    assert calls==[4]
    assert head_calls==({1:4,2:4,6:2} if features=='history' else {2:4,6:2})


def test_cost_sensitive_training_can_condition_choices_on_budget():
    # At low compute penalty, both groups have different correct exits; an
    # enormous penalty makes the cheap exit preferable regardless of accuracy.
    features=np.repeat(np.array([[-1.,0],[1.,0]],dtype=np.float32),16,axis=0)
    logits=np.zeros((32,4,2),dtype=np.float32)
    logits[:,:,1]=5
    logits[:16,1]=[5,0]
    logits[16:,3]=[5,0]
    config=dict(candidates=[2,4],objective='policy',features='base')
    # This tiny dataset gives one optimizer step per epoch. Match the hundreds
    # of updates used by the real-data schedule rather than just 100 steps.
    net,losses=study.train_selector(features,logits,np.zeros(32,dtype=np.int64),config,np.array([.2,1.]),1,epochs=800)
    low=study.selector_exits(net,features,np.array([.2,1.]),{'penalty':.001})
    high=study.selector_exits(net,features,np.array([.2,1.]),{'penalty':4.})
    assert low.tolist()==[2]*16+[4]*16
    assert high.tolist()==[2]*32


def test_success_requires_gain_consistency_and_comparable_compute():
    per_seed={str(i):{'confidence':{'0.6':{'macro_f1':.9,'compute':.6}},
                       'candidate':{'0.6':{'macro_f1':.902,'compute':.6}}} for i in range(5)}
    result=study.summarize(per_seed,['candidate','confidence'],[.6])
    assert result['0.6']['candidate']['passes']
    per_seed['0']['candidate']['0.6']['compute']=.8
    assert not study.summarize(per_seed,['candidate','confidence'],[.6])['0.6']['candidate']['passes']
