"""Prefer an earlier near-best exit; treat computation budgets as ceilings.

python margin_exit_study.py tune
python margin_exit_study.py report

Frozen CNNs/boosted predictors are reused. Only policy settings are selected on
the existing tuning partition. Official test-file I/O is blocked throughout.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from boosted_exit_router import (CANDIDATES,GRID,boosted_errors,costs_for_booster,
                                 execute_boosted,exits_from_errors,mixed_exits,probability_features)
from compare_early_exit import (confidence_from_main,execute_confidence,method_metrics,
                               paired_decisions,validate_development_ids,verify_main_reference)
from development_only import development_only
from exit_outputs import ComputeProfile,ExitOutputs
from model import build_model
from router import file_sha256
from router_study import cache_for_seed,coins_for,load_protocol
from router_study_data import read_official_training,write_json
from tune import THRESHOLDS

MARGINS=tuple(sorted(set([0.,1.]+[round(float(v),9) for v in np.geomspace(.0001,.1,61)]
                         +[round(float(v),4) for v in np.arange(.125,1.001,.025)])))
METHODS=['margin','penalty_ceiling','confidence_ceiling']


def deterministic_policy(setting):
    """Legacy-compatible wrapper; no sampling, interpolation or forced filling."""
    return {'lower':dict(setting),'upper':dict(setting),'weight':0.0,'deterministic':True}


def select_ceiling(points,budget):
    feasible=[point for point in points if point['compute']<=budget+1e-12]
    if not feasible:
        raise ValueError(f'no actual policy can meet compute ceiling {budget}')
    # F1 remains the research metric. Exact F1 ties favour less computation.
    selected=max(feasible,key=lambda p:(p['macro_f1'],-p['compute']))
    return {'budget_ceiling':budget,'setting':selected['setting'],
            'operating':deterministic_policy(selected['setting']),'tuning':selected}


def model_curve(outputs,errors,costs,settings):
    points=[]
    for setting in settings:
        measured=method_metrics(outputs,exits_from_errors(errors,costs,setting),candidates=CANDIDATES,
                                selector_macs=outputs.metadata['selector_macs'],probe_heads=[2])
        points.append({'setting':dict(setting),**{k:measured[k] for k in ['macro_f1','accuracy','compute','mean_exit']}})
    return points


def confidence_curve(outputs):
    probabilities=outputs.probabilities()
    points=[]
    for q in (*THRESHOLDS,1.1):
        setting={'threshold':float(q)}
        measured=method_metrics(outputs,confidence_from_main(probabilities,deterministic_policy(setting),outputs.image_indices,0))
        points.append({'setting':setting,**{k:measured[k] for k in ['macro_f1','accuracy','compute','mean_exit']}})
    return points


def check_manifests(args):
    verify_main_reference()
    for root in [args.study_root,args.boost_root]:
        for path,digest in json.loads((root/'selection_manifest.json').read_text()).items():
            if file_sha256(root/path)!=digest:
                raise ValueError('a frozen predictor or prior policy changed')


def seed_inputs(args,seed,role):
    protocol=load_protocol(args.study_root)
    c=cache_for_seed(args.study_root,args.cache_dir,args.data_dir,seed)
    ids_for_role=protocol['partitions'][role]
    positions=np.flatnonzero(np.isin(c['ids'],ids_for_role))
    ids=c['ids'][positions]
    if len(ids)!=len(ids_for_role) or not np.array_equal(np.sort(ids),np.sort(ids_for_role)):
        raise ValueError('cache does not match the selected development partition')
    if role=='report':
        validate_development_ids(protocol,ids)
    model_path=args.boost_root/f'seed{seed}/{args.stage}.json'
    bundle=json.loads(model_path.read_text())
    checkpoint=args.study_root/f'seed{seed}/backbone.pt'
    if bundle['backbone_hash']!=file_sha256(checkpoint):
        raise ValueError('selector belongs to another backbone')
    profile=ComputeProfile.from_dict(json.loads(str(c['profile'])))
    costs=costs_for_booster(profile,bundle)
    outputs=ExitOutputs(c['logits'][positions],c['labels'][positions],ids,
                        {'split':'development_'+role,'multiply_adds':json.loads(str(c['profile'])),
                         'selector_macs':len(CANDIDATES)*len(bundle['trees'])})
    errors,_=boosted_errors(bundle,probability_features(outputs.logits[:,1,:]))
    return protocol,outputs,errors,costs,bundle,checkpoint,model_path


def tune_policies(args):
    check_manifests(args)
    if (args.out_dir/'margin_report.json').exists():
        raise ValueError('reporting has finished; use a fresh directory')
    protocol=load_protocol(args.study_root)
    spec=dict(version=1,stage=args.stage,margins=list(MARGINS),penalties=list(GRID),
              budgets=protocol['budgets'],policy='earliest exit whose predicted error <= minimum predicted error + margin',
              selection='maximum tuning macro-F1 under each mean-compute ceiling; ties favour lower compute',
              budget_handling='real deterministic policy; no mixture and no filling to target',
              fitting='none: CNN and boosted predictor are frozen',
              partition_protocol_sha256=file_sha256(args.study_root/'protocol.json'),
              limitation='Reused development partitions. No new independent estimate and no official test evaluation.')
    path=args.out_dir/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError('margin experiment settings changed')
    write_json(path,spec)
    for seed in protocol['seeds']:
        _,outputs,errors,costs,bundle,checkpoint,model_path=seed_inputs(args,seed,'tune')
        curves={'margin':model_curve(outputs,errors,costs,[{'margin':float(v)} for v in MARGINS]),
                'penalty_ceiling':model_curve(outputs,errors,costs,[{'penalty':float(v)} for v in GRID]),
                'confidence_ceiling':confidence_curve(outputs)}
        selections={name:{str(b):select_ceiling(points,b) for b in protocol['budgets']} for name,points in curves.items()}
        folder=args.out_dir/f'seed{seed}'
        record=dict(seed=seed,model_sha256=file_sha256(model_path),backbone_sha256=file_sha256(checkpoint),
                    selections=selections,tuning_curves=curves)
        record_path=folder/'tuning.json'
        if record_path.exists() and json.loads(record_path.read_text())!=record:
            raise ValueError('existing tuning record differs')
        write_json(record_path,record)
        for name in ['margin','penalty_ceiling']:
            write_json(folder/f'{name}_selection.json',dict(model_sha256=file_sha256(model_path),stage=args.stage,
                       costs=costs.tolist(),policies={b:r['operating'] for b,r in selections[name].items()},
                       budget_ceilings=protocol['budgets']))
        print(f'Seed {seed}: ceiling policies frozen; margins '+str({b:r['setting'] for b,r in selections['margin'].items()}),flush=True)
    paths=[args.out_dir/'protocol.json',*args.out_dir.glob('seed*/*.json')]
    manifest={'files':{str(p.relative_to(args.out_dir)):file_sha256(p) for p in paths},
              'study_manifest':file_sha256(args.study_root/'selection_manifest.json'),
              'boost_manifest':file_sha256(args.boost_root/'selection_manifest.json')}
    write_json(args.out_dir/'selection_manifest.json',manifest)


def execution_and_timing(backbone,bundle,images,ids,costs,selected,seed,expected,logits):
    checks={}
    for name in METHODS:
        for start in range(0,len(ids),128):
            batch=images[start:start+128]
            batch_ids=ids[start:start+len(batch)]
            operating=selected[name]['operating']
            if name=='confidence_ceiling':
                actual,chosen=execute_confidence(backbone,batch,operating,batch_ids,seed)
            else:
                actual,chosen,_=execute_boosted(backbone,bundle,batch,costs,operating,coins_for(batch_ids,seed))
            exits=expected[name][start:start+len(batch)]
            classes=logits[start:start+len(batch)][np.arange(len(batch)),exits-1].argmax(-1)
            if not (np.array_equal(chosen.numpy(),exits) and np.array_equal(actual.argmax(-1).numpy(),classes)):
                raise RuntimeError('cached margin/ceiling choices differ from actual inference')
        checks[name]={'images':len(ids),'exits_and_classes_match':True}
    return checks


def latency(backbone,bundle,images,ids,costs,selected,seed):
    def one(name,i):
        if name=='confidence_ceiling':
            return execute_confidence(backbone,images[i:i+1],selected[name]['operating'],ids[i:i+1],seed)
        return execute_boosted(backbone,bundle,images[i:i+1],costs,selected[name]['operating'],coins_for(ids[i:i+1],seed))
    times={name:[] for name in METHODS}
    with torch.no_grad():
        for i in range(min(8,len(images))):
            for name in METHODS:
                one(name,i)
        for repeat in range(3):
            order=METHODS[repeat:]+METHODS[:repeat]
            for name in order:
                start=time.perf_counter()
                for i in range(len(images)):
                    one(name,i)
                times[name].append(1000*(time.perf_counter()-start)/len(images))
    return {'images':len(images),'repeats':3,'cpu_threads':torch.get_num_threads(),'milliseconds_per_image':times}


def summarize(per_seed,budgets):
    result={}
    names=METHODS+['previous_model_matched','previous_confidence_matched']
    for b in map(str,budgets):
        result[b]={}
        for name in names:
            values=[seed[b]['methods'][name] for seed in per_seed.values()]
            row={key+'_mean':float(np.mean([v[key] for v in values]))
                 for key in ['accuracy','macro_f1','compute','compute_saved','mean_exit']}
            row['macro_f1_sd']=float(np.std([v['macro_f1'] for v in values],ddof=1))
            row['earliest_correct_common_accuracy']=float(np.mean([v['earliest_correct_common']['accuracy'] for v in values]))
            if name!='confidence_ceiling' and name!='previous_confidence_matched':
                row['earliest_correct_available_accuracy']=float(np.mean([v['earliest_correct_available']['accuracy'] for v in values]))
            diffs=[seed[b]['methods'][name]['macro_f1']-seed[b]['methods']['confidence_ceiling']['macro_f1'] for seed in per_seed.values()]
            row['paired_f1_difference_vs_confidence_ceiling_mean']=float(np.mean(diffs))
            row['paired_f1_difference_vs_confidence_ceiling_sd']=float(np.std(diffs,ddof=1))
            result[b][name]=row
    return result


def report_policies(args):
    out=args.out_dir/'margin_report.json'
    if out.exists():
        raise ValueError('margin report already exists; use a new directory')
    check_manifests(args)
    manifest=json.loads((args.out_dir/'selection_manifest.json').read_text())
    for path,digest in manifest['files'].items():
        if file_sha256(args.out_dir/path)!=digest:
            raise ValueError('a margin setting changed after tuning')
    if (manifest['study_manifest']!=file_sha256(args.study_root/'selection_manifest.json')
            or manifest['boost_manifest']!=file_sha256(args.boost_root/'selection_manifest.json')):
        raise ValueError('frozen predictors changed after margin tuning')
    protocol=load_protocol(args.study_root)
    x,labels,data_hash=read_official_training(args.data_dir)
    if data_hash!=protocol['training_data_sha256']:
        raise ValueError('training corpus differs from protocol')
    per_seed,execution,timings={},{},{}
    previous=json.loads((args.boost_root/'boosted_report.json').read_text())
    for seed in protocol['seeds']:
        _,outputs,errors,costs,bundle,checkpoint,_=seed_inputs(args,seed,'report')
        ids=outputs.image_indices
        if not np.array_equal(outputs.labels,labels[ids]):
            raise ValueError('cached development labels do not match training IDs')
        selected=json.loads((args.out_dir/f'seed{seed}/tuning.json').read_text())['selections']
        old_model=json.loads((args.boost_root/f'seed{seed}/{args.stage}_selection.json').read_text())['policies']
        old_conf=json.loads((args.study_root/f'seed{seed}/confidence_selection.json').read_text())['policies']
        saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
        backbone=build_model(saved['model_config']).eval();backbone.load_state_dict(saved['model_state'])
        rows={};execution[str(seed)]={}
        for b in map(str,protocol['budgets']):
            operating={name:selected[name][b] for name in METHODS}
            chosen={name:exits_from_errors(errors,costs,operating[name]['setting']) for name in METHODS if name!='confidence_ceiling'}
            chosen['confidence_ceiling']=confidence_from_main(outputs.probabilities(),operating['confidence_ceiling']['operating'],ids,seed)
            chosen['previous_model_matched']=mixed_exits(errors,costs,old_model[b],ids,seed)
            chosen['previous_confidence_matched']=confidence_from_main(outputs.probabilities(),old_conf[b],ids,seed)
            measured={}
            for name,exits in chosen.items():
                model_method='confidence' not in name
                measured[name]=method_metrics(outputs,exits,candidates=CANDIDATES if model_method else None,
                                               selector_macs=outputs.metadata['selector_macs'] if model_method else 0,
                                               probe_heads=[2] if model_method else ())
            for name,old_name in [('previous_model_matched',args.stage),('previous_confidence_matched','confidence')]:
                before=previous['per_seed'][str(seed)][old_name][b]
                for key in ['macro_f1','accuracy','compute']:
                    if abs(measured[name][key]-before[key])>1e-12:
                        raise RuntimeError('previous frozen comparison no longer reproduces')
            pairs={name:paired_decisions(outputs,chosen[name],chosen['confidence_ceiling']) for name in ['margin','penalty_ceiling']}
            rows[b]={'methods':measured,'paired_vs_confidence':pairs,
                     'selected':{name:operating[name]['setting'] for name in METHODS}}
            execution[str(seed)][b]=execution_and_timing(backbone,bundle,torch.from_numpy(x[ids]),ids,costs,operating,seed,
                                                         {n:chosen[n] for n in METHODS},outputs.logits)
        timings[str(seed)]=latency(backbone,bundle,torch.from_numpy(x[ids[:32]]),ids[:32],costs,
                                    {name:selected[name]['0.6'] for name in METHODS},seed)
        per_seed[str(seed)]=rows
        print(f'Seed {seed}: new ceiling policies verified on all {len(ids)} development images',flush=True)
    return {'stage':args.stage,'seeds':protocol['seeds'],'unique_development_images':len(protocol['partitions']['report']),
            'selection_manifest_sha256':file_sha256(args.out_dir/'selection_manifest.json'),
            'per_seed':per_seed,'summary':summarize(per_seed,protocol['budgets']),
            'execution_checks':execution,'latency':timings,
            'warning':'Exploratory reuse of development reporting data; no retraining or test evaluation. Budgets are tuning mean-compute ceilings; report compute may drift.'}


def render_report(result,out_dir):
    names=METHODS+['previous_model_matched','previous_confidence_matched']
    lines=['# Earlier near-best exits, without filling the compute budget','',
           'The CNNs and 100-tree error predictors are unchanged. The new rule chooses the earliest candidate whose '
           'predicted error is within epsilon of the best predicted error. Epsilon is in error-probability units: '
           '0.01 means one percentage point.','',
           'For each seed and compute ceiling, epsilon, the old cost penalty and the confidence threshold are selected '
           'using only the 2,000 tuning images. Each uses the best tuning macro-F1 among actual policies under the ceiling; '
           'F1 ties favour lower compute. These three new policies are deterministic: no forced exits, randomized mixing, '
           'or filling unused budget.','',
           'Reporting uses the same previously inspected 2,000 development images per seed. These are exploratory '
           'development results, not independent confirmation. The official test files are blocked before I/O.','',
           '| Tuning ceiling | Method | Classification accuracy | Macro-F1 (SD) | Actual compute | Mean exit |',
           '|---|---|---:|---:|---:|---:|']
    rows=[]
    for b,methods in result['summary'].items():
        for name in names:
            r=methods[name]
            lines.append(f"| {float(b):.0%} | {name} | {r['accuracy_mean']:.2%} | {r['macro_f1_mean']:.4f} "
                         f"({r['macro_f1_sd']:.4f}) | {r['compute_mean']:.2%} | {r['mean_exit_mean']:.2f} |")
            rows.append({'ceiling':b,'method':name,**r})
    lines+=['','The two previous methods retain their old matched-budget policies as before/after controls. '
            'The fair new head-to-head comparison is margin versus confidence_ceiling; penalty_ceiling isolates '
            'the effect of changing budget handling without changing the exit rule. A reporting mean can drift '
            'above its tuning ceiling; no hard per-input or unseen-batch cap is claimed.','',
            '## Exact exit choices and chosen settings','',
            '| Ceiling | New margin: earliest correct available exit | Old matched model: same diagnostic |',
            '|---|---:|---:|']
    for b,methods in result['summary'].items():
        lines.append(f"| {float(b):.0%} | {methods['margin']['earliest_correct_available_accuracy']:.2%} | "
                     f"{methods['previous_model_matched']['earliest_correct_available_accuracy']:.2%} |")
    primary=result['summary']['0.6']
    new,old,baseline=primary['margin'],primary['previous_model_matched'],primary['confidence_ceiling']
    lines+=['',f"At the 60% ceiling, the margin rule uses {new['compute_mean']:.2%} compute versus the old model's "
            f"{old['compute_mean']:.2%}, with macro-F1 {new['macro_f1_mean']:.4f} versus {old['macro_f1_mean']:.4f}. "
            f"The new confidence-ceiling baseline reaches {baseline['macro_f1_mean']:.4f} F1 at "
            f"{baseline['compute_mean']:.2%} compute. The earlier bias lowers our compute and raises exact-exit matching, "
            'but does not establish superiority over confidence stopping.']
    lines+=['','This exact-match diagnostic excludes images with no correct candidate. It is stricter than '
            'classification correctness, and always choosing the cheapest exit can score highly on it while '
            'losing classification accuracy. Both kinds of performance and paired errors are retained in the JSON.','',
            '| Seed | Ceiling | Epsilon | Penalty control | Confidence threshold |','|---|---|---:|---:|---:|']
    for seed,by_budget in result['per_seed'].items():
        for b,row in by_budget.items():
            s=row['selected']
            lines.append(f"| {seed} | {float(b):.0%} | {s['margin']['margin']:.6g} | "
                         f"{s['penalty_ceiling']['penalty']:.6g} | {s['confidence_ceiling']['threshold']:.9g} |")
    lines+=['','## CPU timing at the 60% ceiling','',
            'One image at a time, 32 images and three repeats per seed, one CPU thread. Method order rotates across '
            'repeats. These are measurements of the current implementation, not hardware-independent predictions.','',
            '| Method | Mean milliseconds/image |','|---|---:|']
    for name in METHODS:
        value=np.mean([np.mean(t['milliseconds_per_image'][name]) for t in result['latency'].values()])
        lines.append(f'| {name} | {value:.3f} |')
    verified=sum(c['images'] for seed in result['execution_checks'].values() for budget in seed.values() for c in budget.values())
    lines+=['',f'Actual choices and classes matched cached outputs in {verified:,} image executions. '
            f"Official test access attempts during reporting: {result['data_guard']['blocked_official_test_accesses']}.",'',
            '## Reproduce and use','',
            'Run from the repository root; use a fresh output directory to keep prior reports immutable.','',
            '```sh','python margin_exit_study.py tune --out-dir results/early_exit_margin_reproduction',
            'python margin_exit_study.py report --out-dir results/early_exit_margin_reproduction','```','',
            'The saved margin selection files work with the existing prediction command and frozen model:','',
            '```sh','python boosted_exit_router.py predict --model experiments/boosted_exit_router/seed0/deeper_100.json '
            '--selection experiments/early_exit_margin/seed0/margin_selection.json '
            '--backbone experiments/router_study/seed0/backbone.pt --images images.npy --budget 0.6','```','',
            'The policy JSON has equal lower/upper settings and zero mixture weight for compatibility with the old '
            'inference API; only one deterministic setting executes. A model hash binds each new policy to its predictor. '
            'Weights and old policies are unchanged. The selection manifest freezes tuning records before reporting.','']
    (out_dir/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    # Some diagnostic fields exist only for model selectors; use the union.
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (out_dir/'summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['tune','report'])
    p.add_argument('--study-root',type=Path,default=Path('experiments/router_study'))
    p.add_argument('--boost-root',type=Path,default=Path('experiments/boosted_exit_router'))
    p.add_argument('--cache-dir',type=Path,default=Path('results/router_study'))
    p.add_argument('--data-dir',type=Path,default=Path('data/vision'))
    p.add_argument('--out-dir',type=Path,default=Path('experiments/early_exit_margin'))
    p.add_argument('--stage',choices=['constant','stumps_20','shallow_50','deeper_100'],default='deeper_100')
    p.add_argument('--threads',type=int,default=1)
    args=p.parse_args(argv)
    if args.threads<1:
        p.error('threads must be positive')
    torch.set_num_threads(args.threads)
    with development_only() as state:
        if args.command=='tune':
            return tune_policies(args)
        result=report_policies(args)
        result['data_guard']=state.copy()
        write_json(args.out_dir/'margin_report.json',result)
        render_report(result,args.out_dir)
    print(json.dumps(result['summary']['0.6'],indent=2))
    return result


if __name__=='__main__':
    main()
