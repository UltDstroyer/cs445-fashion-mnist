"""Development-only head-to-head comparison with the confidence rule from main.

    python compare_early_exit.py

No models or thresholds are trained or tuned here. Existing frozen policies are
applied to the same development images. Official test-file access is blocked.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from boosted_exit_router import (CANDIDATES, boosted_errors, costs_for_booster,
                                 execute_boosted, mixed_exits, probability_features)
from development_only import development_only
from exit_outputs import ComputeProfile, ExitOutputs, softmax
from model import build_model
from router import file_sha256
from router_study import cache_for_seed, coins_for, load_protocol
from router_study_data import read_official_training, write_json
from rules import confidence_exits, never_stop, score


def verify_main_reference(path=Path('main_baseline_reference.json')):
    reference = json.loads(Path(path).read_text())
    for name, expected in reference['sources'].items():
        if file_sha256(Path(__file__).parent/name) != expected['sha256']:
            raise ValueError(f'{name} differs from the pinned main baseline')
    return reference


def validate_development_ids(protocol, ids):
    roles = protocol['partitions']
    if set(roles) != {'backbone', 'fit', 'tune', 'report'}:
        raise ValueError('expected the four development-only partitions')
    arrays = [np.asarray(values, dtype=np.int64) for values in roles.values()]
    all_ids = np.concatenate(arrays)
    if len(all_ids) != 60000 or not np.array_equal(np.sort(all_ids), np.arange(60000)):
        raise ValueError('partitions must be disjoint official-training image IDs 0..59999')
    ids = np.asarray(ids)
    if (ids.ndim != 1 or len(ids) != len(np.unique(ids)) or len(ids) != len(roles['report'])
            or not np.array_equal(np.sort(ids), np.sort(roles['report']))):
        raise ValueError('comparison must use exactly the reserved development reporting IDs')


def confidence_from_main(probabilities, operating, ids, seed):
    """Apply the actual rule from main, with frozen per-image mixture thresholds."""
    high = coins_for(ids, seed) < operating['weight']
    thresholds = np.where(high, operating['upper']['threshold'], operating['lower']['threshold'])
    return confidence_exits(probabilities, thresholds[:, None])


def method_metrics(outputs, exits, *, candidates=None, selector_macs=0, probe_heads=()):
    """Use main's scoring and add only the extra work this selector executes."""
    exits = np.asarray(exits)
    profile = outputs.compute_profile()
    result = score(outputs, exits, all_heads=candidates is None)
    if candidates is not None:
        if not np.isin(exits, candidates).all():
            raise ValueError('selector chose an exit outside its action set')
        extra = np.full(len(exits), selector_macs, dtype=np.int64)
        for probe in probe_heads:
            extra += profile.heads[probe-1]*(exits != probe)
        result['compute'] += float(extra.mean())/profile.full
    predicted = outputs.logits[np.arange(len(exits)), exits-1].argmax(-1)
    correct = outputs.logits.argmax(-1) == outputs.labels[:, None]
    allowed = np.arange(2, outputs.num_exits+1)
    eligible = correct[:, allowed-1].any(-1)
    earliest = allowed[correct[:, allowed-1].argmax(-1)]
    exact = (exits == earliest) & eligible
    chosen_correct = predicted == outputs.labels
    earlier_correct = (correct & (np.arange(1, outputs.num_exits+1)[None, :] >= 2)
                       & (np.arange(1, outputs.num_exits+1)[None, :] < exits[:, None])).any(-1)
    full_correct = correct[:, -1]
    result.update(
        images=len(exits), compute_saved=1-result['compute'], mean_exit=float(exits.mean()),
        earliest_correct_common=dict(eligible_images=int(eligible.sum()), matches=int(exact.sum()),
                                     accuracy=float(exact.sum()/eligible.sum()) if eligible.any() else None,
                                     always_exit2_accuracy=float((earliest[eligible] == 2).mean()) if eligible.any() else None),
        avoidable_errors=int((~chosen_correct & eligible).sum()),
        wrong_before_first_correct=int((~chosen_correct & eligible & (exits < earliest)).sum()),
        overthinking_errors=int((~chosen_correct & earlier_correct).sum()),
        correct_early_final_wrong=int((chosen_correct & ~full_correct).sum()),
        wrong_early_final_correct=int((~chosen_correct & full_correct).sum()))
    if candidates is not None:
        c = np.array(candidates)
        exists = correct[:, c-1].any(-1)
        ideal = c[correct[:, c-1].argmax(-1)]
        result['earliest_correct_available'] = dict(
            candidates=list(candidates), eligible_images=int(exists.sum()),
            matches=int(((exits == ideal) & exists).sum()),
            accuracy=float((exits[exists] == ideal[exists]).mean()) if exists.any() else None,
            always_cheapest_accuracy=float((ideal[exists] == c[0]).mean()) if exists.any() else None,
            uniform_random_expected_accuracy=1/len(c))
    return result


def paired_decisions(outputs, model_exits, baseline_exits):
    predictions = outputs.logits.argmax(-1)
    i = np.arange(len(outputs.labels))
    model_right = predictions[i, np.asarray(model_exits)-1] == outputs.labels
    base_right = predictions[i, np.asarray(baseline_exits)-1] == outputs.labels
    return dict(model_only_correct=int((model_right & ~base_right).sum()),
                baseline_only_correct=int((base_right & ~model_right).sum()),
                both_correct=int((model_right & base_right).sum()),
                both_wrong=int((~model_right & ~base_right).sum()),
                earlier_than_baseline=int((model_exits < baseline_exits).sum()),
                same_exit=int((model_exits == baseline_exits).sum()),
                later_than_baseline=int((model_exits > baseline_exits).sum()))


def cost_aware_choice(outputs, chosen, candidates, costs, operating, ids, seed):
    """Oracle diagnostics on router decisions; forced endpoints are excluded."""
    high = coins_for(ids, seed) < operating['weight']
    settings = [operating['upper'] if h else operating['lower'] for h in high]
    controlled = np.array(['penalty' in s for s in settings])
    penalties = np.array([s.get('penalty', 0) for s in settings])
    wrong = outputs.logits.argmax(-1)[:, np.array(candidates)-1] != outputs.labels[:, None]
    risk = wrong + penalties[:, None]*costs[None, :]
    optimal = np.asarray(candidates)[risk.argmin(-1)]
    selected = np.searchsorted(candidates, chosen)
    regret = risk[np.arange(len(chosen)), selected]-risk.min(-1)
    return dict(router_decisions=int(controlled.sum()), forced_endpoints=int((~controlled).sum()),
                oracle_matches=int(((chosen == optimal) & controlled).sum()),
                oracle_accuracy=float((chosen[controlled] == optimal[controlled]).mean()) if controlled.any() else None,
                always_cheapest_accuracy=float((optimal[controlled] == candidates[0]).mean()) if controlled.any() else None,
                mean_observed_regret=float(regret[controlled].mean()) if controlled.any() else None)


@torch.no_grad()
def execute_confidence(backbone, images, operating, ids, seed):
    high = coins_for(ids, seed) < operating['weight']
    thresholds = np.where(high, operating['upper']['threshold'], operating['lower']['threshold'])
    running = np.arange(len(images))
    # The sequential callback receives only active rows, so preserve the mapping
    # as images stop. No later logits are inspected.
    def stop(number, history):
        nonlocal running
        # Match main's float64 NumPy confidence calculation even at thresholds
        # extremely close to one, rather than changing its rounding semantics.
        yes = softmax(history[:, -1].cpu().numpy()).max(-1) >= thresholds[running]
        running = running[~yes]
        return torch.from_numpy(yes)
    return backbone.predict_sequential(images, stop, min_exit=2)


def summarize_runs(per_seed, budgets):
    result = {}
    for b in map(str, budgets):
        result[b] = {}
        for name in ['model', 'confidence', 'never_stop', 'always_exit2']:
            rows = [s[b][name] for s in per_seed.values()]
            item = {key+'_mean': float(np.mean([r[key] for r in rows]))
                    for key in ['accuracy', 'macro_f1', 'compute', 'compute_saved', 'mean_exit']}
            item['macro_f1_sd'] = float(np.std([r['macro_f1'] for r in rows], ddof=1)) if len(rows)>1 else 0
            item['common_earliest_correct_accuracy'] = float(np.mean([r['earliest_correct_common']['accuracy'] for r in rows]))
            if name == 'model':
                item['available_earliest_correct_accuracy'] = float(np.mean([r['earliest_correct_available']['accuracy'] for r in rows]))
                item['always_cheapest_available_accuracy'] = float(np.mean([r['earliest_correct_available']['always_cheapest_accuracy'] for r in rows]))
                values = [s[b]['cost_aware_choice']['oracle_accuracy'] for s in per_seed.values()]
                item['cost_aware_oracle_accuracy'] = float(np.mean([v for v in values if v is not None]))
            result[b][name] = item
        paired = [s[b]['paired'] for s in per_seed.values()]
        result[b]['paired_totals'] = {key: int(sum(p[key] for p in paired)) for key in paired[0]}
        differences = [s[b]['model']['macro_f1']-s[b]['confidence']['macro_f1'] for s in per_seed.values()]
        result[b]['paired_f1_difference'] = dict(mean=float(np.mean(differences)), sd=float(np.std(differences,ddof=1)))
    return result


def render_report(result, directory):
    lines = ['# Model vs confidence: development-only early-exit comparison', '',
             'The same five frozen CNNs and 2,000 development images per CNN are used for both methods. '
             'These images have already been inspected during development; this is a regression comparison, '
             'not a new independent estimate. No weights, thresholds or mixture settings were fitted here.', '',
             f"Baseline source is pinned to main commit `{result['main_reference']['main_commit']}`. "
             'Both scoring and confidence stopping call the code from main.', '',
             '| Expected compute | Method | Classification accuracy | Macro-F1 | Actual compute | Mean exit | Earliest correct exit, common actions |',
             '|---|---|---:|---:|---:|---:|---:|']
    csv_rows = []
    for b, rows in result['summary'].items():
        for name in ['model', 'confidence', 'never_stop', 'always_exit2']:
            r = rows[name]
            lines.append(f"| {float(b):.0%} | {name} | {r['accuracy_mean']:.2%} | {r['macro_f1_mean']:.4f} | "
                         f"{r['compute_mean']:.2%} | {r['mean_exit_mean']:.2f} | {r['common_earliest_correct_accuracy']:.2%} |")
            csv_rows.append(dict(budget=b, method=name, classification_accuracy=r['accuracy_mean'],macro_f1=r['macro_f1_mean'],
                                  compute=r['compute_mean'],mean_exit=r['mean_exit_mean'],
                                  earliest_correct_common=r['common_earliest_correct_accuracy']))
    lines += ['', '## What exit-selection accuracy means', '',
              'An earliest-correct match is counted only when at least one allowed exit is correct. '
              'Examples for which every allowed exit is wrong are excluded from this diagnostic. '
              'The common action set is exits 2–10; the model itself can choose only exits 2, 4, 6 and 10. '
              'Its available-action diagnostic therefore uses its own four exits and has a separate denominator.', '',
              '| Expected compute | Model: earliest correct available exit | Always cheapest: same target | Uniform random: expected | Cost-aware oracle match |',
              '|---|---:|---:|---:|---:|']
    for b, rows in result['summary'].items():
        r = rows['model']
        lines.append(f"| {float(b):.0%} | {r['available_earliest_correct_accuracy']:.2%} | "
                     f"{r['always_cheapest_available_accuracy']:.2%} | 25.00% | {r['cost_aware_oracle_accuracy']:.2%} |")
    lines += ['', 'The cost-aware oracle minimizes observed classification error plus the actual frozen policy penalty times '
              'compute. It excludes forced mixture endpoints. All oracle labels are diagnostics after routing and never enter '
              'inference. Predicting the exact cheapest correct exit is a stricter task than obtaining a correct clothing label. '
              'Always choosing exit 2 can score highly on the exact-exit diagnostic while losing classification accuracy.', '',
              '## Correctness and execution checks', '',
              '- Minimum exit 2; valid candidate exits; last-exit fallback; never-stop equals the final head.',
              '- Main compute accounting plus the selector/probe work actually executed; fixed exits pay for their own head.',
              '- Cached choices and classes match actual inference on every development reporting image for both methods.',
              '- Paired wins, losses, overthinking errors, premature wrong exits and exit distributions are in the JSON.',
              f"- Actual inference checked on {result['verified_image_executions']:,} seed/budget/method image executions.",
              '- The guarded test suite uses synthetic arrays; official Fashion-MNIST test filenames are blocked before I/O.',
              f"- Official test access attempts during this comparison: {result['data_guard']['blocked_official_test_accesses']}.", '',
              'Full counts and source/model/policy hashes: `comparison.json`. Flat metrics: `summary.csv`. '
              'Reproduce in a fresh output directory with `python compare_early_exit.py --out-dir results/early_exit_comparison`.','']
    (directory/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    with (directory/'summary.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(csv_rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(csv_rows)


def run_comparison(args):
    reference = verify_main_reference()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError('output exists; choose a new directory')
    protocol = load_protocol(args.study_root)
    # Verify sealed weights and settings before loading any images.
    for root in [args.study_root, args.boost_root]:
        manifest = json.loads((root/'selection_manifest.json').read_text())
        for path, digest in manifest.items():
            if file_sha256(root/path) != digest:
                raise ValueError('a frozen model or policy changed')
    x, labels, data_hash = read_official_training(args.data_dir)
    if data_hash != protocol['training_data_sha256']:
        raise ValueError('development training corpus differs from the frozen protocol')
    per_seed, sources = {}, {}
    verified = 0
    for seed in protocol['seeds']:
        cache = cache_for_seed(args.study_root,args.cache_dir,args.data_dir,seed)
        positions = np.flatnonzero(np.isin(cache['ids'],protocol['partitions']['report']))
        ids = cache['ids'][positions]
        validate_development_ids(protocol,ids)
        if not np.array_equal(cache['labels'][positions], labels[ids]):
            raise ValueError('cached labels do not match official training IDs')
        profile = ComputeProfile.from_dict(json.loads(str(cache['profile'])))
        outputs = ExitOutputs(cache['logits'][positions],labels[ids],ids,{'split':'development','multiply_adds':json.loads(str(cache['profile']))})
        root = args.boost_root/f'seed{seed}'
        model_path, policy_path = root/(args.stage+'.json'), root/(args.stage+'_selection.json')
        bundle, selected = json.loads(model_path.read_text()), json.loads(policy_path.read_text())
        checkpoint = args.study_root/f'seed{seed}/backbone.pt'
        if bundle['backbone_hash'] != file_sha256(checkpoint):
            raise ValueError('selector belongs to another backbone')
        costs = costs_for_booster(profile,bundle)
        np.testing.assert_allclose(costs,selected['costs'],rtol=0,atol=1e-12)
        errors, comparisons = boosted_errors(bundle,probability_features(outputs.logits[:,1,:]))
        confidence_path = args.study_root/f'seed{seed}/confidence_selection.json'
        confidence_policies = json.loads(confidence_path.read_text())['policies']
        saved = torch.load(checkpoint,weights_only=True,map_location='cpu')
        backbone = build_model(saved['model_config']).eval()
        backbone.load_state_dict(saved['model_state'])
        rows = {}
        for b, operating in selected['policies'].items():
            model_exits = mixed_exits(errors,costs,operating,ids,seed)
            baseline_exits = confidence_from_main(outputs.probabilities(),confidence_policies[b],ids,seed)
            row = dict(model=method_metrics(outputs,model_exits,candidates=CANDIDATES,
                                            selector_macs=len(CANDIDATES)*len(bundle['trees']),probe_heads=[2]),
                       confidence=method_metrics(outputs,baseline_exits),
                       never_stop=method_metrics(outputs,never_stop(len(ids),outputs.num_exits)),
                       always_exit2=method_metrics(outputs,np.full(len(ids),2),candidates=[2]),
                       paired=paired_decisions(outputs,model_exits,baseline_exits),
                       cost_aware_choice=cost_aware_choice(outputs,model_exits,CANDIDATES,costs,operating,ids,seed))
            row['model']['tree_comparisons_mean'] = float(comparisons.mean())
            for start in range(0,len(ids),128):
                batch_ids = ids[start:start+128]
                images = torch.from_numpy(x[batch_ids])
                actual, chosen, _ = execute_boosted(backbone,bundle,images,costs,operating,coins_for(batch_ids,seed))
                baseline_actual, baseline_chosen = execute_confidence(backbone,images,confidence_policies[b],batch_ids,seed)
                for actual_logits, actual_exits, expected in [(actual,chosen,model_exits),(baseline_actual,baseline_chosen,baseline_exits)]:
                    expected_exits = expected[start:start+len(batch_ids)]
                    expected_classes = outputs.logits[start:start+len(batch_ids)][np.arange(len(batch_ids)),expected_exits-1].argmax(-1)
                    if not (np.array_equal(actual_exits.numpy(),expected_exits)
                            and np.array_equal(actual_logits.argmax(-1).numpy(),expected_classes)):
                        raise RuntimeError(f'cached and executable stopping disagree at seed {seed}, budget {b}')
                    verified += len(batch_ids)
            rows[b] = row
        per_seed[str(seed)] = rows
        sources[str(seed)] = dict(backbone=file_sha256(checkpoint),model=file_sha256(model_path),
                                  policies=file_sha256(policy_path),confidence_policies=file_sha256(confidence_path))
        print(f'Seed {seed}: both methods verified on all {len(ids)} development images at every budget',flush=True)
    return dict(main_reference=reference,model_stage=args.stage,seeds=protocol['seeds'],
                unique_development_images=len(protocol['partitions']['report']),
                data_scope='previously used reporting subset of the official training corpus; no fitting or tuning',
                policy_hashes=sources,per_seed=per_seed,summary=summarize_runs(per_seed,protocol['budgets']),
                verified_image_executions=verified)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,default=Path('experiments/router_study'))
    parser.add_argument('--boost-root',type=Path,default=Path('experiments/boosted_exit_router'))
    parser.add_argument('--cache-dir',type=Path,default=Path('results/router_study'))
    parser.add_argument('--data-dir',type=Path,default=Path('data/vision'))
    parser.add_argument('--out-dir',type=Path,default=Path('experiments/early_exit_comparison'))
    parser.add_argument('--stage',choices=['constant','stumps_20','shallow_50','deeper_100'],default='deeper_100')
    parser.add_argument('--threads',type=int,default=1)
    args = parser.parse_args(argv)
    if args.threads<1:
        parser.error('threads must be positive')
    torch.set_num_threads(args.threads)
    with development_only() as state:
        result = run_comparison(args)
        result['data_guard'] = state.copy()
        args.out_dir.mkdir(parents=True,exist_ok=True)
        write_json(args.out_dir/'comparison.json',result)
        render_report(result,args.out_dir)
    print(json.dumps(result['summary']['0.6'],indent=2))
    return result


if __name__=='__main__':
    main()
