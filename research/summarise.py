from pathlib import Path
import os,json
ROOT=Path(__file__).resolve().parent;R=ROOT/'results';FIG=R/'figures';FIG.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(ROOT/'.mplcache')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
a=pd.read_csv(R/'audit_sources.csv');n=pd.read_csv(R/'audit_neighbours.csv')
summary=json.loads((R/'audit_summary.json').read_text());pred=json.loads((R/'prediction_results.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7,4.3))
for label,color,name in [(0,'#246b8e','Legitimate'),(1,'#bd6234','Fraud')]:
 g=[x for x in summary if x['label']==label];ax.plot([x['radius_id'] for x in g],[100*x['paired_coverage'] for x in g],marker='o',color=color,label=name)
ax.set(xticks=[0,1,2],xticklabels=['Pilot Q25','Pilot Q50 (primary)','Pilot Q75'],ylabel='Paired audit coverage (%)',ylim=(0,105),title='Coverage depends on the neighbourhood radius')
ax.axhline(100,linestyle=':',color='grey',label='Independent-only generation');ax.legend();fig.tight_layout();fig.savefig(FIG/'coverage.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.3))
for label,color,name,off in [(0,'#246b8e','Legitimate',-.07),(1,'#bd6234','Fraud',.07)]:
 g=[x for x in summary if x['label']==label];x=np.array([x['radius_id'] for x in g])+off;m=np.array([x['mean_difference'] for x in g]);lo=np.array([x['ci95'][0] for x in g]);hi=np.array([x['ci95'][1] for x in g]);ax.errorbar(x,m,yerr=[m-lo,hi-m],fmt='o',capsize=4,color=color,label=name)
ax.axhline(0,color='grey',linewidth=1);ax.set(xticks=[0,1,2],xticklabels=['Pilot Q25','Pilot Q50 (primary)','Pilot Q75'],ylabel='Mean paired L1 difference',title='Independent minus observed attribution change');ax.legend();fig.tight_layout();fig.savefig(FIG/'paired_effects.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.3))
for name,color in [('logistic','#246b8e'),('forest','#bd6234')]:
 p=np.load(R/f'{name}_test_predictions.npz');pr,re,_=precision_recall_curve(p['label'],p['score']);ax.plot(re,pr,color=color,label=name)
ax.axhline(pred['forest']['test']['prevalence'],color='grey',linestyle=':',label='Test prevalence');ax.set(xlabel='Recall',ylabel='Precision',title='Held-out precision and recall',ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(FIG/'precision_recall.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(8,4),sharex=True,sharey=True)
for label,ax in enumerate(axes):
 g=n[(n.radius_id==1)&(n.label==label)];ax.scatter(g.observed_score_change,g.observed_l1,s=12,alpha=.5,label='Observed',color='#246b8e');ax.scatter(g.independent_score_change,g.independent_l1,s=12,alpha=.5,label='Independent',color='#bd6234');ax.set(title='Legitimate' if label==0 else 'Fraud',xlabel='Absolute score change')
axes[0].set_ylabel('Attribution L1 change');axes[1].legend(fontsize=8);fig.suptitle('Primary-radius neighbour diagnostics');fig.tight_layout();fig.savefig(FIG/'score_attribution.png',dpi=160);plt.close(fig)
extra={}
for label,g in a[a.radius_id==1].groupby('label'):
 kept=g[g.paired_eligible];excluded=g[~g.paired_eligible];count=len(kept);total=len(g);p=count/total;z=1.95996398454;den=1+z*z/total;center=(p+z*z/(2*total))/den;half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
 extra[str(label)]={'eligible':count,'excluded':len(excluded),'wilson_coverage_ci95':[center-half,center+half],'retained_mean_score':float(kept.score.mean()),'excluded_mean_score':float(excluded.score.mean()),'retained_median_score':float(kept.score.median()),'excluded_median_score':float(excluded.score.median())}
pv=pred['forest']['validation']['prevalence'];pt=pred['forest']['test']['prevalence'];dist=np.abs(n.independent_distance-n.observed_distance)
extra['diagnostics']={'constant_validation_prevalence_test_brier':pt*(1-pv)**2+(1-pt)*pv**2,'mean_absolute_distance_mismatch':float(dist.mean()),'max_absolute_distance_mismatch':float(dist.max()),'neighbour_rows':len(n),'primary_neighbour_rows':int((n.radius_id==1).sum()),'seconds_total_audit_source':float(a.seconds.sum()),'seconds_median_source':float(a.seconds.median()),'seconds_max_source':float(a.seconds.max())}
(R/'secondary_descriptive.json').write_text(json.dumps(extra,indent=2))
assert len(a)==1200;assert n.groupby(['radius_id','row_id']).size().eq(5).all()
assert (dist<=np.maximum(.01,.05*n.observed_distance)+1e-12).all();assert a.paired_eligible.sum()*5==len(n)
print(json.dumps(extra,indent=2))
