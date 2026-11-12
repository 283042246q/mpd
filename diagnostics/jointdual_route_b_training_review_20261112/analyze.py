"""Analyze existing JSONL only; no model loading, forward, or training."""
import json, math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
summary={}; curves={}; selections=[]
for directory in sorted((ROOT/'data_trained_models/jointdual_route_b').iterdir()):
    rows=[json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
    vals=[r for r in rows if 'validation_p' in r]; tail=rows[-10000:]
    best={k:min(vals,key=lambda r:r[k])['step'] for k in ('validation_p','validation_z','validation_loss')}
    sample={r['step']:r for r in vals}
    summary[directory.name]=dict(last=vals[-1],best_steps=best,
        contiguous_steps=all(r['step']==i+1 for i,r in enumerate(rows)),
        nonfinite_records=sum(any(isinstance(v,float) and not math.isfinite(v) for v in r.values()) for r in rows),
        validation_count=len(vals),minimum_validation_coverage=min(r['validation_coverage'] for r in vals),
        last10k_train_mean={k:sum(r[k] for r in tail)/len(tail) for k in ('p','z','grad_norm')},
        last10k_clipping_fraction=sum(r['grad_norm']>.5 for r in tail)/len(tail),
        maximum_logged_out_of_range=max(r['spatial_out_of_range_fraction'] for r in rows),
        improvement_200k_300k_percent={k:100*(sample[200000][k]-sample[300000][k])/sample[200000][k] for k in ('validation_p','validation_z')})
    for step in sorted({200000,300000,best['validation_loss']}):
        path=directory/f'step-{step:08d}.pt'
        selections.append(dict(model=directory.name,step=step,checkpoint=str(path),exists=path.is_file(),
            purpose='200k budget comparison' if step==200000 else 'final / best validation candidate'))
    curves[directory.name]=vals
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2))
(OUT/'checkpoints.json').write_text(json.dumps(selections,indent=2))
fig,axes=plt.subplots(1,3,figsize=(15,4))
for name,rows in curves.items():
    x=[r['step']/1000 for r in rows]
    for ax,key in zip(axes,('validation_p','validation_z','validation_tau')):
        if key not in rows[0]:continue
        ax.plot(x,[r[key] for r in rows],label=name)
for ax,title in zip(axes,('Spatial epsilon MSE','Timing epsilon MSE (compare within representation)','Tau epsilon MSE')):
    ax.set_title(title,fontsize=10);ax.set_xlabel('Optimizer steps (thousands)');ax.set_xlim(5,300);ax.grid(alpha=.25);ax.legend(fontsize=7)
axes[0].set_ylim(.038,.057); axes[1].set_ylim(.26,.40); axes[2].set_ylim(.26,.46)
fig.tight_layout();fig.savefig(OUT/'validation_curves.png',dpi=160)
print(json.dumps({k:{a:v for a,v in d.items() if a not in ('last',)} for k,d in summary.items()},indent=2))
