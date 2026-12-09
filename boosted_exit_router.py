"""Staged fallback: predict exit errors with small residual-boosted trees.

This starts with a constant predictor and adds 20 decision stumps, then 50
depth-2 trees, then 100 depth-3 trees. Each tree predicts all four exit errors.
Only exit-2 probabilities are inputs; the CNN is frozen and is run once.
Training requires scikit-learn. Exported models use JSON and NumPy for inference.
The CLI refuses to run unless the frozen neural study triggered the fallback.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from exit_outputs import ComputeProfile
from model import build_model
from router import file_sha256
from router_study import (GRID,cache_for_seed,coins_for,full_cost_array,load_protocol,measure,
                           operating_point,summarize)
from router_study_data import read_official_training,write_json

CANDIDATES = [2,4,6,10]
STAGES = {
    "constant":dict(trees=0,depth=0,lr=.1),
    "stumps_20":dict(trees=20,depth=1,lr=.1),
    "shallow_50":dict(trees=50,depth=2,lr=.1),
    "deeper_100":dict(trees=100,depth=3,lr=.1),
}


def probability_features(logits):
    """Use the same float32 softmax in cached training and actual inference."""
    return torch.from_numpy(np.asarray(logits,dtype=np.float32)).softmax(-1).numpy()


def tree_values(tree,x):
    """Execute exported public tree arrays, including exact comparison counts."""
    x=np.asarray(x,dtype=np.float32)
    left,right=np.array(tree["left"]),np.array(tree["right"])
    feature,threshold=np.array(tree["feature"]),np.array(tree["threshold"])
    values=np.array(tree["values"])
    nodes=np.zeros(len(x),dtype=np.int64)
    comparisons=np.zeros(len(x),dtype=np.int64)
    while True:
        active=np.flatnonzero(left[nodes]!=-1)
        if not len(active):
            break
        n=nodes[active]
        go_left=x[active,feature[n]]<=threshold[n]
        nodes[active]=np.where(go_left,left[n],right[n])
        comparisons[active]+=1
    return values[nodes],comparisons


def export_tree(estimator):
    t=estimator.tree_
    return dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),
                threshold=t.threshold.tolist(),values=t.value[:,:,0].tolist())


def boosted_errors(bundle,features):
    """One ensemble prediction: initial mean plus residual corrections."""
    result=np.broadcast_to(np.asarray(bundle["initial"],dtype=np.float64),(len(features),len(bundle["initial"]))).copy()
    comparisons=np.zeros(len(features),dtype=np.int64)
    for tree in bundle["trees"]:
        values,counts=tree_values(tree,features)
        result+=bundle["lr"]*values
        comparisons+=counts
    return np.clip(result,0,1),comparisons


def fit_booster(features,wrong,stage,seed):
    from sklearn.tree import DecisionTreeRegressor
    import sklearn
    config=STAGES[stage]
    features=np.asarray(features,dtype=np.float32)
    wrong=np.asarray(wrong,dtype=np.float64)
    prediction=np.broadcast_to(wrong.mean(0),wrong.shape).copy()
    result=dict(version=1,type="residual_boosted_exit_router",stage=stage,initial=wrong.mean(0).tolist(),
                lr=config["lr"],trees=[],candidates=CANDIDATES,features="exit-2 class probabilities",
                sklearn_training_version=str(sklearn.__version__),seed=seed,training_mse=[])
    for step in range(config["trees"]):
        estimator=DecisionTreeRegressor(max_depth=config["depth"],min_samples_leaf=32,random_state=seed*1000+step)
        estimator.fit(features,wrong-prediction)
        exported=export_tree(estimator)
        exported_values,_=tree_values(exported,features)
        np.testing.assert_allclose(exported_values,estimator.predict(features),rtol=0,atol=1e-12)
        prediction+=config["lr"]*exported_values
        result["trees"].append(exported)
        result["training_mse"].append(float(np.mean((wrong-prediction)**2)))
    return result


def costs_for_booster(profile,bundle):
    candidates=np.array(CANDIDATES)
    # The implemented residual update is one multiply-add per output and tree.
    # Branch comparisons are different operations and are reported separately.
    gate_macs=len(CANDIDATES)*len(bundle["trees"])
    return (profile.cumulative(all_heads=False)[candidates-1]+profile.heads[1]*(candidates!=2)+gate_macs)/profile.full


def exits_from_errors(errors,costs,setting):
    """Use an early near-best margin choice or the existing error-plus-cost rule."""
    if "force" in setting:
        return np.full(len(errors),setting["force"],dtype=np.int64)
    if "margin" in setting:
        margin=float(setting["margin"])
        values=np.asarray(errors,dtype=np.float64)
        if ("penalty" in setting or not np.isfinite(margin) or margin<0 or values.ndim!=2
                or values.shape[1]!=len(CANDIDATES) or not np.isfinite(values).all()):
            raise ValueError("margin must be finite and nonnegative, with one finite error per candidate")
        eligible=values<=values.min(-1,keepdims=True)+margin
        return np.array(CANDIDATES)[eligible.argmax(-1)]
    return np.array(CANDIDATES)[(errors+setting["penalty"]*costs[None,:]).argmin(-1)]


def mixed_exits(errors,costs,operating,ids,seed):
    return np.where(coins_for(ids,seed)<operating["weight"],
                    exits_from_errors(errors,costs,operating["upper"]),exits_from_errors(errors,costs,operating["lower"]))


@torch.no_grad()
def execute_boosted(backbone,bundle,images,costs,operating,coins):
    h=backbone.blocks[1](backbone.blocks[0](backbone._stem(images)))
    probe=backbone.heads[1](h)
    errors,comparisons=boosted_errors(bundle,probe.softmax(-1).numpy())
    use_hi=np.asarray(coins)<operating["weight"]
    exits=np.where(use_hi,exits_from_errors(errors,costs,operating["upper"]),exits_from_errors(errors,costs,operating["lower"]))
    chosen=torch.from_numpy(exits)
    result=torch.empty((len(images),backbone.num_classes),dtype=images.dtype)
    stopped=chosen==2
    result[stopped]=probe[stopped]
    running=torch.arange(len(images))[~stopped]
    h=h[~stopped]
    for k in range(3,backbone.num_exits+1):
        if not len(running):
            break
        h=backbone.blocks[k-1](h)
        stopped=chosen[running]==k
        if stopped.any():
            result[running[stopped]]=backbone.heads[k-1](h[stopped])
        running,h=running[~stopped],h[~stopped]
    return result,chosen,comparisons


def require_fallback(study_root):
    report=json.loads((Path(study_root)/"neural_report.json").read_text())
    if not report["boosting_fallback_required"]:
        raise ValueError("a neural change passed; the conditional boosting fallback was not triggered")
    return report


def fit_stages(args):
    require_fallback(args.study_root)
    protocol=load_protocol(args.study_root)
    if (args.out_dir/"boosted_report.json").exists():
        raise ValueError("boosted reporting is complete; do not refit selected models")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    config=dict(stages=STAGES,candidates=CANDIDATES,inputs="exit-2 class probabilities only",
                fit_images=8000,target="observed per-exit error",objective="multi-output squared-error gradient boosting",
                min_samples_leaf=32,budgets=protocol["budgets"],
                neural_failure_report_sha256=file_sha256(args.study_root/"neural_report.json"),
                note="Tree comparisons are reported separately from convolution/linear/residual multiply-adds.")
    path=args.out_dir/"protocol.json"
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError("boosting protocol differs")
    write_json(path,config)
    for seed in protocol["seeds"]:
        c=cache_for_seed(args.study_root,args.cache_dir,args.data_dir,seed)
        fit=np.flatnonzero(np.isin(c["ids"],protocol["partitions"]["fit"]))
        tuning=np.flatnonzero(np.isin(c["ids"],protocol["partitions"]["tune"]))
        features=probability_features(c["logits"][:,1,:])
        wrong=(c["logits"].argmax(-1)[:,np.array(CANDIDATES)-1]!=c["labels"][:,None]).astype(np.float64)
        profile=ComputeProfile.from_dict(json.loads(str(c["profile"])))
        for stage in STAGES:
            folder=args.out_dir/f"seed{seed}"
            model_path,selection_path=folder/f"{stage}.json",folder/f"{stage}_selection.json"
            if model_path.exists() and selection_path.exists():
                continue
            start=time.perf_counter()
            bundle=fit_booster(features[fit],wrong[fit],stage,seed)
            bundle.update(backbone_hash=str(c["backbone_hash"]),study_protocol_hash=str(c["protocol_hash"]))
            costs=costs_for_booster(profile,bundle)
            errors,_=boosted_errors(bundle,features[tuning])
            settings=[{"penalty":float(p)} for p in GRID]+[{"force":2},{"force":10}]
            points=[dict(setting=s,**measure(c["logits"][tuning],c["labels"][tuning],exits_from_errors(errors,costs,s),full_cost_array(CANDIDATES,costs))) for s in settings]
            selection=dict(costs=costs.tolist(),policies={str(b):operating_point(points,b) for b in protocol["budgets"]},tuning_curve=points)
            write_json(model_path,bundle)
            write_json(selection_path,selection)
            print(f"Seed {seed} {stage}: {len(bundle['trees'])} trees, {time.perf_counter()-start:.1f}s",flush=True)
    paths=[*args.out_dir.glob('seed*/*.json'),args.out_dir/'protocol.json']
    write_json(args.out_dir/"selection_manifest.json",{str(p.relative_to(args.out_dir)):file_sha256(p) for p in paths})


def benchmark(backbone,bundle,images,costs,operating,confidence_policy,coins):
    """Small single-image CPU timing check; repeat spread is retained."""
    def confidence(image,coin):
        setting=confidence_policy['upper'] if coin<confidence_policy['weight'] else confidence_policy['lower']
        threshold=setting['threshold']
        return backbone.predict_sequential(image,lambda n,h:h[:,-1].softmax(-1).max(-1).values>=threshold,min_exit=2)
    with torch.no_grad():
        for i in range(min(8,len(images))):
            execute_boosted(backbone,bundle,images[i:i+1],costs,operating,coins[i:i+1])
            confidence(images[i:i+1],coins[i])
        times={'boosted':[],'confidence':[]}
        for _ in range(3):
            for name in times:
                start=time.perf_counter()
                for i in range(len(images)):
                    if name=='boosted':
                        execute_boosted(backbone,bundle,images[i:i+1],costs,operating,coins[i:i+1])
                    else:
                        confidence(images[i:i+1],coins[i])
                times[name].append(1000*(time.perf_counter()-start)/len(images))
    return dict(images=len(images),repeats=3,cpu_threads=torch.get_num_threads(),milliseconds_per_image=times)


def report_stages(args):
    neural=require_fallback(args.study_root)
    out=args.out_dir/'boosted_report.json'
    if out.exists():
        raise ValueError('boosted report already exists; do not rerun reporting')
    manifest=json.loads((args.out_dir/'selection_manifest.json').read_text())
    for path,digest in manifest.items():
        if file_sha256(args.out_dir/path)!=digest:
            raise ValueError('a boosted model or selected policy changed after fitting')
    protocol=load_protocol(args.study_root)
    x,_,_=read_official_training(args.data_dir)
    per_seed,checks,timings={},{},{}
    for seed in protocol['seeds']:
        c=cache_for_seed(args.study_root,args.cache_dir,args.data_dir,seed)
        positions=np.flatnonzero(np.isin(c['ids'],protocol['partitions']['report']))
        ids,logits,labels=c['ids'][positions],c['logits'][positions],c['labels'][positions]
        features=probability_features(logits[:,1,:])
        saved=torch.load(args.study_root/f'seed{seed}/backbone.pt',weights_only=True,map_location='cpu')
        backbone=build_model(saved['model_config']).eval()
        backbone.load_state_dict(saved['model_state'])
        rows={'confidence':neural['per_seed'][str(seed)]['confidence']}
        confidence_policies=json.loads((args.study_root/f'seed{seed}/confidence_selection.json').read_text())['policies']
        checks[str(seed)],timings[str(seed)]={},{}
        for stage in STAGES:
            folder=args.out_dir/f'seed{seed}'
            bundle=json.loads((folder/f'{stage}.json').read_text())
            selected=json.loads((folder/f'{stage}_selection.json').read_text())
            costs=np.array(selected['costs'])
            errors,comparisons=boosted_errors(bundle,features)
            rows[stage]={}
            for b,operating in selected['policies'].items():
                exits=mixed_exits(errors,costs,operating,ids,seed)
                rows[stage][b]=measure(logits,labels,exits,full_cost_array(CANDIDATES,costs))
                rows[stage][b].update(tree_comparisons_mean=float(comparisons.mean()),tree_comparisons_max=int(comparisons.max()),
                                      selector_multiply_adds=len(CANDIDATES)*len(bundle['trees']))
                count=min(128,len(ids))
                actual,chosen,counts=execute_boosted(backbone,bundle,torch.from_numpy(x[ids[:count]]),costs,operating,coins_for(ids[:count],seed))
                expected=logits[np.arange(count),exits[:count]-1].argmax(-1)
                if not (np.array_equal(chosen.numpy(),exits[:count]) and np.array_equal(actual.argmax(-1).numpy(),expected)):
                    raise RuntimeError(f'boosted cached and executable routing disagree: {seed}/{stage}/{b}')
                checks[str(seed)][f'{stage}/{b}']=dict(images=count,exits_and_classes_match=True)
            timings[str(seed)][stage]=benchmark(backbone,bundle,torch.from_numpy(x[ids[:32]]),costs,selected['policies']['0.6'],
                                                confidence_policies['0.6'],coins_for(ids[:32],seed))
            print(f'Seed {seed} {stage}: frozen policies reported; execution and latency checked',flush=True)
        per_seed[str(seed)]=rows
    summary=summarize(per_seed,[*STAGES,'confidence'],protocol['budgets'])
    # A constant predictor is a reference, not a learned boosting improvement.
    for budget in summary.values():
        budget['constant']['passes']=False
    passing=[name for name in STAGES if name!='constant' and summary['0.6'][name]['passes']]
    result=dict(summary=summary,per_seed=per_seed,execution_checks=checks,latency=timings,passing_stages=passing,
                selection_manifest_sha256=file_sha256(args.out_dir/'selection_manifest.json'),
                caveat='Exploratory staged fallback after the predefined neural failure criterion. Same reporting partition; official test untouched. '
                       'MAC fractions exclude tree branch comparisons; counts and measured implementation latency are reported separately.')
    write_json(out,result)
    print(json.dumps({'primary':summary['0.6'],'passing_stages':passing},indent=2),flush=True)
    return result


def predict_images(args):
    bundle=json.loads(args.model.read_text())
    if file_sha256(args.backbone)!=bundle['backbone_hash']:
        raise ValueError('model belongs to a different backbone')
    selected=json.loads(args.selection.read_text())
    if selected.get('model_sha256') is not None and file_sha256(args.model)!=selected['model_sha256']:
        raise ValueError('selected policy belongs to a different exit-selector model')
    saved=torch.load(args.backbone,weights_only=True,map_location='cpu')
    backbone=build_model(saved['model_config']).eval()
    backbone.load_state_dict(saved['model_state'])
    x=np.load(args.images,allow_pickle=False)
    if x.ndim!=4 or x.shape[1:]!=(1,28,28) or len(x)==0 or not np.issubdtype(x.dtype,np.floating) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('images must be float [N,1,28,28], scaled to [0,1]')
    if args.out.exists():
        raise ValueError('prediction output already exists')
    outputs,exits,comparisons=[],[],[]
    for start in range(0,len(x),128):
        batch=torch.from_numpy(x[start:start+128].astype(np.float32))
        logits,chosen,counts=execute_boosted(backbone,bundle,batch,np.array(selected['costs']),selected['policies'][str(args.budget)],
                                           coins_for(np.arange(start,start+len(batch)),args.seed))
        outputs.extend(logits.argmax(-1).tolist());exits.extend(chosen.tolist());comparisons.extend(counts.tolist())
    write_json(args.out,dict(predictions=outputs,exits=exits,tree_comparisons=comparisons))
    print('Saved:',args.out)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ['fit','report']:
        p=commands.add_parser(name)
        p.add_argument('--study-root',type=Path,default=Path('experiments/router_study'))
        p.add_argument('--out-dir',type=Path,default=Path('experiments/boosted_exit_router'))
        p.add_argument('--cache-dir',type=Path,default=Path('results/router_study'))
        p.add_argument('--data-dir',type=Path,default=Path('data/vision'))
        p.add_argument('--threads',type=int,default=1)
    p=commands.add_parser('predict')
    for name in ['model','selection','backbone','images']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results/boosted_router_predictions.json'))
    p.add_argument('--budget',type=float,choices=[.4,.6,.8],default=.6)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--threads',type=int,default=1)
    args=parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    return fit_stages(args) if args.command=='fit' else report_stages(args) if args.command=='report' else predict_images(args)


if __name__=='__main__':
    main()
