"""Exploratory robustness extension; preserves every primary output."""
from pathlib import Path
import json,hashlib,time,os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import pandas as pd
import joblib,shap
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,confusion_matrix
HERE=Path(__file__).resolve().parent;R=HERE/'results';O=R/'extension';O.mkdir(exist_ok=True)
P=json.loads((HERE/'protocol.json').read_text());E=json.loads((HERE/'extension_protocol.json').read_text());start=time.perf_counter()
original_hashes={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['audit_sources.csv','audit_neighbours.csv','prediction_results.json','audit_summary.json']}
b=joblib.load(R/'prototype_bundle.joblib');F=b['features'];V=b['variable_features'];k=P['neighbours'];nv=len(V)
df=pd.read_csv(HERE.parent/'data/Base.csv',usecols=F+['month','fraud_bool']);df['source']=df.source.map(b['source_map']);assert not df.isna().any().any()
ids=pd.read_csv(R/'training_row_ids.csv').row_id.to_numpy();train=df.loc[ids];audit_ids=pd.read_csv(R/'audit_row_ids.csv').row_id.to_numpy();audit=df.loc[audit_ids]
scale=b['scale'];lo=b['lower'];hi=b['upper'];limits=np.unique(train.proposed_credit_limit);radius=float(b['radii'][1]);forest=b['model']
def indexes(ref):
 out={}
 for key,g in ref.groupby(P['fixed_features']):
  if len(g)>=k:
   a=g[F].to_numpy(float);out[tuple(key)]=(a,NearestNeighbors(n_neighbors=min(k+10,len(g)),n_jobs=2).fit(a[:,:nv]/scale))
 return out
def near(x,ix):
 pair=ix.get(tuple(x[nv:]))
 if pair is None:return np.empty((0,len(F))),np.empty(0)
 a,nn=pair;ds,ii=nn.kneighbors((x[:nv]/scale).reshape(1,-1));ok=ds[0]>1e-9;return a[ii[0][ok]][:k],ds[0][ok][:k]
def generate(x,d,rng):
 for attempt in range(P['maximum_directions_per_neighbour']):
  direction=rng.normal(size=nv);direction/=np.linalg.norm(direction);z=x.copy();z[:nv]+=direction*d*scale
  for c in P['integer_features']:z[V.index(c)]=np.round(z[V.index(c)])
  j=V.index('proposed_credit_limit');z[j]=limits[np.argmin(abs(limits-z[j]))];actual=np.linalg.norm((z[:nv]-x[:nv])/scale)
  if np.all(z[:nv]>=lo) and np.all(z[:nv]<=hi) and actual>1e-9 and abs(actual-d)<=max(.01,.05*d):return z,actual
 return None,None
def attrib(model,a):
 exp=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw');v=exp.shap_values(a,check_additivity=True)
 v=v[1] if isinstance(v,list) else np.asarray(v)[:,:,1]
 score=model.predict_proba(a)[:,1];err=np.max(np.abs(float(np.asarray(exp.expected_value)[1])+v.sum(axis=1)-score));assert err<1e-10
 return v,score,float(err)
ix=indexes(b['reference']);sources=[];observed=[];distances=[];rids=[];labels=[]
for rid,row in audit.iterrows():
 x=row[F].to_numpy(float);ns,ds=near(x,ix)
 if len(ds)==k and ds[-1]<=radius:sources.append(x);observed.append(ns);distances.append(ds);rids.append(int(rid));labels.append(int(row.fraud_bool))
sources=np.array(sources);observed=np.array(observed);distances=np.array(distances);labels=np.array(labels)
primary=pd.read_csv(R/'audit_sources.csv');assert set(rids)==set(primary[(primary.radius_id==1)&primary.paired_eligible].row_id)
a0,score,recon=attrib(forest,sources);ao,so,er=attrib(forest,observed.reshape(-1,len(F)));recon=max(recon,er);obs_l1=np.median(np.abs(ao.reshape(-1,k,len(F))-a0[:,None,:]).sum(axis=2),axis=1)
rows=[];first_generated=None;all_recon=[recon];failures=0
for rep in range(E['direction_repetitions']):
 generated=[];eligible=[];mismatches=[]
 for i,(x,ds) in enumerate(zip(sources,distances)):
  rng=np.random.default_rng(E['direction_seed_base']+rep*1000000+rids[i]);gs=[]
  for d in ds:
   z,actual=generate(x,d,rng)
   if z is not None:gs.append(z);mismatches.append(abs(actual-d))
  if len(gs)==k:generated.append(gs);eligible.append(i)
  else:failures+=1
 if rep==0:assert len(eligible)==len(sources);first_generated=np.array(generated)
 generated=np.array(generated);ei=np.array(eligible);ag,sg,er=attrib(forest,generated.reshape(-1,len(F)));all_recon.append(er)
 ind=np.median(np.abs(ag.reshape(-1,k,len(F))-a0[ei,None,:]).sum(axis=2),axis=1)
 for j,i in enumerate(ei):rows.append({'repetition':rep,'row_id':rids[i],'label':int(labels[i]),'observed_l1':float(obs_l1[i]),'independent_l1':float(ind[j]),'difference':float(ind[j]-obs_l1[i])})
 print('Direction repetition',rep+1,'complete',flush=True)
rr=pd.DataFrame(rows);rr.to_csv(O/'direction_sources.csv',index=False)
directions=[]
for (rep,label),g in rr.groupby(['repetition','label']):directions.append({'repetition':int(rep),'label':int(label),'n':len(g),'mean_difference':float(g.difference.mean())})
reference=[];ref=b['reference'];small=ref.sample(15000,random_state=20261106);extra=train.loc[~train.index.isin(ref.index)].sample(30000,random_state=20261106);large=pd.concat([ref,extra[F]])
for size,rf in [(15000,small),(30000,ref),(60000,large)]:
 ri=indexes(rf)
 for label,g in audit.groupby('fraud_bool'):
  ds=[]
  for x in g[F].to_numpy(float):ns,dist=near(x,ri);ds.append(float(dist[-1]) if len(dist)==k else float('inf'))
  reference.append({'reference_size':size,'label':int(label),'n':len(g),'eligible':int(np.sum(np.array(ds)<=radius)),'coverage':float(np.mean(np.array(ds)<=radius))})
print('Reference-size check complete',flush=True)
X=train[F].to_numpy(float);y=train.fraud_bool.to_numpy();val=df[df.month.isin(P['validation_months'])];test=df[df.month.isin(P['test_months'])];Xv=val[F].to_numpy(float);yv=val.fraud_bool.to_numpy();Xt=test[F].to_numpy(float);yt=test.fraud_bool.to_numpy()
model_rows=[];model_source_rows=[]
for seed in [P['seed']]+E['additional_forest_seeds']:
 model=forest if seed==P['seed'] else RandomForestClassifier(**{**forest.get_params(),'random_state':seed})
 if seed!=P['seed']:model.fit(X,y)
 sv=model.predict_proba(Xv)[:,1];pr,rec,thresholds=precision_recall_curve(yv,sv);f=2*pr[:-1]*rec[:-1]/np.maximum(pr[:-1]+rec[:-1],1e-15);th=float(thresholds[np.argmax(f)]);st=model.predict_proba(Xt)[:,1];tn,fp,fn,tp=confusion_matrix(yt,st>=th).ravel()
 aa,ss,er=attrib(model,np.concatenate([sources,observed.reshape(-1,len(F)),first_generated.reshape(-1,len(F))]));all_recon.append(er);n=len(sources);aa0=aa[:n];aao=aa[n:n+n*k].reshape(n,k,len(F));aag=aa[n+n*k:].reshape(n,k,len(F));dd=np.median(abs(aag-aa0[:,None,:]).sum(axis=2),axis=1)-np.median(abs(aao-aa0[:,None,:]).sum(axis=2),axis=1)
 model_rows.append({'seed':seed,'average_precision':float(average_precision_score(yt,st)),'roc_auc':float(roc_auc_score(yt,st)),'threshold':th,'precision':float(tp/(tp+fp)),'recall':float(tp/(tp+fn)),'tp':int(tp),'fp':int(fp),'legitimate_mean_difference':float(dd[labels==0].mean()),'fraud_mean_difference':float(dd[labels==1].mean())})
 for i,d in enumerate(dd):model_source_rows.append({'seed':seed,'row_id':rids[i],'label':int(labels[i]),'difference':float(d)})
 print('Model seed',seed,'complete',flush=True)
pd.DataFrame(model_source_rows).to_csv(O/'model_seed_sources.csv',index=False)
for n,h in original_hashes.items():assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h
report={'status':E['status'],'date':'2026-11-06','direction_summaries':directions,'generation_failures':failures,'reference_summaries':reference,'model_summaries':model_rows,'maximum_reconstruction_error':max(all_recon),'original_outputs_unchanged':True,'elapsed_seconds':time.perf_counter()-start,'protocol_sha256':hashlib.sha256((HERE/'extension_protocol.json').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'original_hashes':original_hashes}
(O/'robustness_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
