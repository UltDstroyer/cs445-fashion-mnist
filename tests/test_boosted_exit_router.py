import json

import numpy as np
import pytest
import torch

import boosted_exit_router as boost
from exit_outputs import ComputeProfile
from model import MultiExitCNN


def test_exported_tree_matches_sklearn_and_counts_comparisons():
    from sklearn.tree import DecisionTreeRegressor
    rng=np.random.default_rng(0)
    x=rng.normal(size=(100,3)).astype(np.float32)
    y=np.column_stack((x[:,0]>0,x[:,1]>0)).astype(float)
    tree=DecisionTreeRegressor(max_depth=2,random_state=0).fit(x,y)
    exported=boost.export_tree(tree)
    values,counts=boost.tree_values(exported,x)
    np.testing.assert_array_equal(values,tree.predict(x))
    assert counts.min()>=1 and counts.max()<=2
    assert boost.tree_values(json.loads(json.dumps(exported)),x)[0].tolist()==values.tolist()


def test_residual_boosting_improves_over_constant_and_has_finite_error_scores():
    rng=np.random.default_rng(10)
    x=rng.normal(size=(500,3)).astype(np.float32)
    wrong=np.column_stack([x[:,0]>0,x[:,0]<0,x[:,1]>0,x[:,1]<0]).astype(float)
    constant=boost.fit_booster(x,wrong,'constant',0)
    fitted=boost.fit_booster(x,wrong,'stumps_20',0)
    constant_errors,_=boost.boosted_errors(constant,x)
    errors,comparisons=boost.boosted_errors(fitted,x)
    assert np.mean((errors-wrong)**2)<np.mean((constant_errors-wrong)**2)/2
    assert len(fitted['trees'])==20 and np.all(comparisons==20)
    assert np.isfinite(errors).all() and np.all((errors>=0)&(errors<=1))
    np.testing.assert_array_equal(errors,boost.boosted_errors(json.loads(json.dumps(fitted)),x)[0])


def test_tree_compute_and_backbone_costs_are_separate_from_comparisons():
    profile=ComputeProfile(10,(100,)*10,(3,)*10)
    bundle={'trees':[{}]*20}
    costs=boost.costs_for_booster(profile,bundle)
    np.testing.assert_allclose(costs*profile.full,np.array([10+200+3,10+400+6,10+600+6,10+1000+6])+80)


def test_fallback_is_conditional(tmp_path):
    (tmp_path/'neural_report.json').write_text(json.dumps({'boosting_fallback_required':False}))
    with pytest.raises(ValueError):
        boost.require_fallback(tmp_path)
    (tmp_path/'neural_report.json').write_text(json.dumps({'boosting_fallback_required':True}))
    assert boost.require_fallback(tmp_path)['boosting_fallback_required']


def test_boosted_router_executes_only_one_prefix_and_the_selected_heads(monkeypatch):
    torch.manual_seed(14)
    model=MultiExitCNN().eval()
    x=torch.rand(4,1,28,28)
    with torch.no_grad():
        reference=model(x)
    bundle=dict(initial=[.4,.3,.2,.1],lr=.1,trees=[])
    operating=dict(lower={'force':2},upper={'force':6},weight=.5)
    head_calls={}
    hooks=[]
    for i,head in enumerate(model.heads,1):
        hooks.append(head.register_forward_hook(lambda m,args,out,i=i:head_calls.update({i:len(out)})))
    monkeypatch.setattr(model,'forward',lambda *args:pytest.fail('full forward during boosted routing'))
    try:
        logits,exits,counts=boost.execute_boosted(model,bundle,x,np.array([.2,.4,.6,1.]),operating,np.array([.1,.8,.2,.9]))
    finally:
        for hook in hooks:
            hook.remove()
    assert exits.tolist()==[6,2,6,2] and head_calls=={2:4,6:2}
    assert counts.tolist()==[0]*4
    torch.testing.assert_close(logits,reference[torch.arange(4),exits-1],rtol=1e-5,atol=1e-6)
