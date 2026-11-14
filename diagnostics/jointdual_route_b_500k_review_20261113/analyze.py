"""Analyze saved logs only; never import/load/execute a model."""
import collections
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data_trained_models/jointdual_route_b'
OUT = Path(__file__).resolve().parent
runs = {}
for directory in sorted(BASE.iterdir()):
    if not (directory / 'metrics.jsonl').is_file():
        continue
    config = json.loads((directory / 'config.json').read_text())
    vals = {}; tail = collections.deque(maxlen=10000)
    count = nonfinite = duplicates = gaps = 0
    prior_step = None
    for line in (directory / 'metrics.jsonl').open():
        row = json.loads(line)
        count += 1
        nonfinite += any(isinstance(v, float) and not math.isfinite(v) for v in row.values())
        if prior_step is not None and row['step'] != prior_step+1:
            gaps += 1
        prior_step = row['step']
        tail.append(row)
        if 'validation_p' in row:
            duplicates += row['step'] in vals
            vals[row['step']] = row
    rows = list(vals.values())
    means = {k:sum(r[k] for r in tail)/len(tail) for k in ('p','z','grad_norm')}
    runs[directory.name] = dict(config=config, validation=rows, records=count,
        last_step=prior_step, nonfinite_records=nonfinite, nonconsecutive_steps=gaps,
        duplicate_validation_steps=duplicates, tail10k=means,
        tail10k_clipping_fraction=sum(r['grad_norm'] > config['training']['gradient_clip_norm'] for r in tail)/len(tail),
        min_validation_coverage=min(r['validation_coverage'] for r in rows))


def model_name(name):
    return name.split('_from')[0]


def full_curve(name):
    run = runs[name]
    combined = {r['step']:r for r in runs[model_name(name)]['validation']}
    # For KIN-c, the 400k -> 500k continuation lives in a second directory.
    for source in run['config'].get('resume_history', []):
        parent = Path(source['checkpoint']).parent.name
        source_step = source['source_step']
        if parent in runs:
            combined.update({r['step']:r for r in runs[parent]['validation'] if r['step'] <= source_step})
    combined.update({r['step']:r for r in run['validation']})
    return [combined[k] for k in sorted(combined)]

summary = {}; choices = []
for name, run in runs.items():
    if run['last_step'] < 500000:
        continue
    curve = full_curve(name)
    by_step = {r['step']:r for r in curve}
    end = by_step[500000]
    best = {key:min((r for r in curve if r['step'] > 300000), key=lambda r:r[key])
            for key in ('validation_p','validation_z','validation_loss')}
    gain = {str(start):{key:100*(by_step[start][key]-end[key])/by_step[start][key]
                       for key in ('validation_p','validation_z','validation_loss')}
            for start in (300000,400000)}
    def window(lo, hi, key):
        rows = [r[key] for r in curve if lo <= r['step'] <= hi]
        return sum(rows)/len(rows)
    late_change = {key:100*(window(491000,500000,key)/window(451000,460000,key)-1)
                   for key in ('validation_p','validation_z')}
    summary[name] = dict(model=model_name(name), lr=run['config']['training']['learning_rate'],
        end={k:v for k,v in end.items() if k.startswith('validation_')},
        best={k:dict(step=r['step'],value=r[k]) for k,r in best.items()},
        improvement_percent=gain, late_window_change_percent=late_change,
        tail10k=run['tail10k'],tail10k_clipping_fraction=run['tail10k_clipping_fraction'],
        nonfinite_records=run['nonfinite_records'],nonconsecutive_steps=run['nonconsecutive_steps'],
        min_validation_coverage=run['min_validation_coverage'])
    for step in sorted({500000,best['validation_loss']['step']}):
        path=BASE/name/f'step-{step:08d}.pt'
        choices.append(dict(model=model_name(name),run=name,learning_rate=summary[name]['lr'],step=step,
            checkpoint_relative_to_data_trained_models=str(path.relative_to(ROOT/'data_trained_models')),
            exists=path.is_file(),purpose='fixed-budget final' if step==500000 else 'best total validation loss'))
(OUT/'analysis.json').write_text(json.dumps(dict(completed_500k=summary,
    all_run_metadata={n:{k:v for k,v in r.items() if k!='validation'} for n,r in runs.items()}),indent=2))
(OUT/'checkpoints.json').write_text(json.dumps(choices,indent=2))

os.environ.setdefault('MPLCONFIGDIR','/tmp/mpd-routeb-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(4, 2, figsize=(12, 13))
for row, model in enumerate(('kin_c_multi','kin_tau_r_multi','world_c_multi','world_tau_r_multi')):
    for name,data in summary.items():
        if data['model'] != model:
            continue
        curve = [r for r in full_curve(name) if r['step'] >= 300000]
        for col,key in enumerate(('validation_p','validation_z')):
            axes[row,col].plot([r['step']/1000 for r in curve],[r[key] for r in curve],label=f"lr={data['lr']:g}")
    partial=f'{model}_from300k_lr1e-5'
    if partial in runs:
        curve=[r for r in full_curve(partial) if r['step']>=300000]
        for col,key in enumerate(('validation_p','validation_z')):
            axes[row,col].plot([r['step']/1000 for r in curve],[r[key] for r in curve],label='lr=1e-5 (ends 400k)',linestyle='--')
    for col,key in enumerate(('P epsilon MSE','Z epsilon MSE')):
        ax=axes[row,col];ax.set_title(f'{model}: {key}');ax.set_xlabel('Optimizer steps (thousands)');ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(OUT/'continuation_curves.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4))
for name,data in summary.items():
    if data['model'] not in ('kin_tau_r_multi','world_tau_r_multi'):
        continue
    curve=[r for r in full_curve(name) if r['step']>=300000]
    for ax,key in zip(axes,('validation_tau','validation_r')):
        ax.plot([r['step']/1000 for r in curve],[r[key] for r in curve],label=f"{data['model']}, {data['lr']:g}")
for ax,key in zip(axes,('tau epsilon MSE','r epsilon MSE')):
    ax.set_title(key);ax.set_xlabel('Optimizer steps (thousands)');ax.legend(fontsize=7);ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(OUT/'tau_r_curves.png',dpi=160)
for n,s in summary.items():
    print(n, 'end',round(s['end']['validation_p'],7),round(s['end']['validation_z'],7),
        'gain300',s['improvement_percent']['300000'],'gain400',s['improvement_percent']['400000'],
        'latechange',s['late_window_change_percent'],'tail',s['tail10k'],
        'best', {k:v['step'] for k,v in s['best'].items()})
assert all(c['exists'] for c in choices), 'Missing selected checkpoint'
