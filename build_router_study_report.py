"""Regenerate readable tables, CSVs and figures from saved study reports."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def build(root,filename,title):
    root=Path(root)
    report=json.loads((root/filename).read_text())
    rows=[]
    lines=[f'# {title}','',
           'Five CNN seeds; the same 2,000 reporting images per seed. These are exploratory training-corpus holdout results. '
           'The official test set was not evaluated. SD is across model seeds, not a confidence interval over images.','']
    for budget,methods in report['summary'].items():
        lines += [f'## {float(budget):.0%} expected-compute target','',
                  '| Method | Macro-F1 mean (SD) | Actual compute | F1 difference vs confidence (SD) | Passes criterion |',
                  '|---|---:|---:|---:|---|']
        for method,value in methods.items():
            lines.append(f"| {method} | {value['macro_f1_mean']:.4f} ({value['macro_f1_sd']:.4f}) | "
                         f"{value['compute_mean']:.2%} | {value['diff_vs_confidence_mean']:+.4f} "
                         f"({value['diff_vs_confidence_sd']:.4f}) | {'yes' if value['passes'] else 'no'} |")
            rows.append(dict(budget=budget,method=method,**value))
        lines.append('')
    lines += ['Success is defined at the primary 60% target: mean paired gain at least 0.001 and larger than its '
              'across-seed SD, with mean compute no more than confidence plus 0.01. Flags at other budgets are secondary diagnostics. '
              'The criterion is descriptive; it does not correct for multiple comparisons.','',
              'Each image executes one sampled policy. Macro-F1 comes from its actual selected class; no F1 interpolation is used. '
              'Expected compute was matched on tuning data; actual reporting compute is shown above.','',
              '![Primary comparison](primary_comparison.png)','']
    if 'boosting_fallback_required' in report:
        lines += [f"Neural variants passing at 60%: {', '.join(report['passing_changes']) or 'none'}.",
                  f"Conditional boosting fallback required: {'yes' if report['boosting_fallback_required'] else 'no'}.",'']
    else:
        lines += ['Boosting starts from a constant exit-error reference and adds residual trees. '
                  'Tree branch comparisons are excluded from MAC fractions and explicitly reported in the JSON; '
                  'each residual update contributes one MAC per candidate and tree.','',
                  '## Measured CPU latency at 60%','',
                  'Mean of five seeds and three timing repeats, 32 images per seed, one image at a time. '
                  'This times the current Python/NumPy/PyTorch implementation and is not a hardware-independent result.','',
                  '| Stage | Boosted ms/image | Paired confidence ms/image |','|---|---:|---:|']
        for stage in report['latency']['0']:
            boost=np.mean([np.mean(seed[stage]['milliseconds_per_image']['boosted']) for seed in report['latency'].values()])
            confidence=np.mean([np.mean(seed[stage]['milliseconds_per_image']['confidence']) for seed in report['latency'].values()])
            lines.append(f'| {stage} | {boost:.3f} | {confidence:.3f} |')
        lines.append('')
    checks=[check for seed in report['execution_checks'].values() for check in seed.values()]
    assert all(c['exits_and_classes_match'] for c in checks)
    lines += [f"Execution checks: {len(checks)} frozen seed/method/budget combinations; "
              f"{sum(c['images'] for c in checks):,} image executions matched cached exit choices and classes.",'',
              f'Source data: `{filename}`. Rebuild with `python build_router_study_report.py`.','']
    (root/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    with (root/'comparison.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    primary=report['summary']['0.6']
    names=[name for name in primary if name!='confidence']
    means=[primary[n]['diff_vs_confidence_mean']*100 for n in names]
    sds=[primary[n]['diff_vs_confidence_sd']*100 for n in names]
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    ax.bar(np.arange(len(names)),means,yerr=sds,capsize=4,color=['#197c5b' if v>0 else '#af4b4b' for v in means],alpha=.85)
    ax.axhline(0,color='#333333',linewidth=1)
    ax.set_xticks(np.arange(len(names)),[n.replace('_','\n') for n in names],fontsize=9)
    ax.set_ylabel('Macro-F1 difference (percentage points)')
    ax.set_title(title+' — 60% expected compute')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(root/'primary_comparison.png',dpi=170)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-root',type=Path,default=Path('experiments/router_study'))
    p.add_argument('--boost-root',type=Path,default=Path('experiments/boosted_exit_router'))
    args=p.parse_args()
    if (args.study_root/'neural_report.json').exists():
        build(args.study_root,'neural_report.json','Neural exit-selector ablations')
    if (args.boost_root/'boosted_report.json').exists():
        build(args.boost_root,'boosted_report.json','Staged boosted exit selection')


if __name__=='__main__':
    main()
