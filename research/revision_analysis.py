"""Post-study verification and descriptive sensitivity checks, 5 November 2026.
Does not refit models, select thresholds, or overwrite primary results.
"""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, brier_score_loss

HERE=Path(__file__).resolve().parent
R=HERE/'results'
def read(n): return json.loads((R/n).read_text())
P=json.loads((HERE/'protocol.json').read_text())
manifest=read('execution_manifest.json')
assert hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()==manifest['protocol_sha256']
assert hashlib.sha256((HERE/'run_research.py').read_bytes()).hexdigest()==manifest['script_sha256']
prediction=read('prediction_results.json')
checks={}
for name in ['forest','logistic']:
 a=np.load(R/f'{name}_test_predictions.npz');y=a['label'];s=a['score'];record=prediction[name]['test']
 tn,fp,fn,tp=confusion_matrix(y,s>=record['threshold']).ravel()
 got={'average_precision':average_precision_score(y,s),'roc_auc':roc_auc_score(y,s),'brier':brier_score_loss(y,s),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
 for k,v in got.items(): assert np.isclose(v,record[k],rtol=1e-12,atol=1e-12),(name,k)
 checks[name]=got
src=pd.read_csv(R/'audit_sources.csv');nb=pd.read_csv(R/'audit_neighbours.csv')
assert len(src)==1200 and not src.duplicated(['radius_id','row_id']).any()
assert len(nb)==1445
assert np.all(np.abs(nb.independent_distance-nb.observed_distance)<=np.maximum(.01,.05*nb.observed_distance)+1e-12)
brng=np.random.default_rng(P['seed']+50)
summ=read('audit_summary.json')
for item,((rad,label),g) in zip(summ,src.groupby(['radius_id','label'])):
 e=g[g.paired_eligible];d=e.paired_difference.to_numpy()
 assert len(e)==item['paired_eligible']
 assert np.isclose(d.mean(),item['mean_difference'])
 ci=np.quantile(brng.choice(d,size=(2000,len(d)),replace=True).mean(axis=1),[.025,.975])
 assert np.allclose(ci,item['ci95'],atol=1e-12,rtol=1e-12)
 for _,row in e.iterrows():
  pair=nb[(nb.radius_id==rad)&(nb.row_id==row.row_id)]
  assert len(pair)==5
  assert np.isclose(np.median(pair.independent_l1)-np.median(pair.observed_l1),row.paired_difference)
common=[];influence=[]
for label in [0,1]:
 groups=[src[(src.label==label)&(src.radius_id==r)&src.paired_eligible] for r in range(3)]
 ids=set.intersection(*(set(g.row_id) for g in groups))
 for r,g in enumerate(groups):
  q=g[g.row_id.isin(ids)]
  common.append({'label':label,'radius_id':r,'sources':len(q),'mean_difference':float(q.paired_difference.mean()),'mean_observed_l1':float(q.observed_l1.mean()),'mean_independent_l1':float(q.independent_l1.mean()),'mean_observed_distance':float(q.observed_distance.mean())})
 d=groups[1].paired_difference.to_numpy()
 leave=(d.sum()-d)/(len(d)-1)
 influence.append({'label':label,'sources':len(d),'negative_sources':int((d<0).sum()),'positive_sources':int((d>0).sum()),'leave_one_out_mean_min':float(leave.min()),'leave_one_out_mean_max':float(leave.max())})
report={'analysis_date':'2026-11-05','status':'post-study descriptive verification and sensitivity; not prespecified confirmatory analysis','prediction_recalculation':checks,'primary_bootstrap_reproduced':True,'all_source_medians_reproduced':True,'distance_acceptance_verified':True,'common_cohort':common,'primary_leave_one_out':influence,'input_sha256':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['audit_sources.csv','audit_neighbours.csv','prediction_results.json','audit_summary.json']}}
(R/'revision_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
