"""Run the declared computational study. No mock or pre-filled findings."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import json,time,hashlib,platform,sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_recall_curve,
    precision_score,recall_score,f1_score,confusion_matrix,brier_score_loss)
from sklearn.neighbors import NearestNeighbors
import joblib
import shap

HERE=Path(__file__).resolve().parent
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
P=json.loads((HERE/'protocol.json').read_text())
SEED=P['seed'];rng=np.random.default_rng(SEED)
VAR=P['variable_features'];FIX=P['fixed_features'];FEATURES=VAR+FIX
DATA=HERE.parent/'data'/'Base.csv'
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=False),encoding='utf-8')
def log(msg):print(msg,flush=True)
def stratified(frame,n,seed):
    return pd.concat([g.sample(min(n,len(g)),random_state=seed+int(c)) for c,g in frame.groupby('fraud_bool')]).sort_index()
def metrics(y,s,t):
    pred=s>=t;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'n':len(y),'fraud':int(np.sum(y)),'prevalence':float(np.mean(y)),
        'average_precision':average_precision_score(y,s),'roc_auc':roc_auc_score(y,s),
        'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),
        'f1':f1_score(y,pred,zero_division=0),'false_positive_rate':fp/(fp+tn),
        'false_negative_rate':fn/(tp+fn),'alert_fraction':float(pred.mean()),'brier':brier_score_loss(y,s),
        'threshold':float(t),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

start=time.perf_counter(); log('Reading and profiling original BAF Base file')
df=pd.read_csv(DATA,usecols=FEATURES+['fraud_bool','month'])
assert len(df)==1000000
assert not df.isna().any().any()
assert set(df.fraud_bool.unique())=={0,1}
source_map={v:i for i,v in enumerate(sorted(df.loc[df.month.isin(P['train_months']),'source'].unique()))}
df['source']=df['source'].map(source_map)
assert not df.source.isna().any()
train_pool=df[df.month.isin(P['train_months'])]
val=df[df.month.isin(P['validation_months'])]
test=df[df.month.isin(P['test_months'])]
train=train_pool.sample(min(P['train_sample'],len(train_pool)),random_state=SEED).sort_index()
assert not set(train.index)&set(val.index);assert not set(train.index)&set(test.index)
save('data_profile.json',{'sha256':hashlib.file_digest(DATA.open('rb'),'sha256').hexdigest(),
 'rows':len(df),'features':FEATURES,'source_map':source_map,
 'months':df.groupby('month').fraud_bool.agg(['count','sum','mean']).to_dict('index'),
 'training_pool':len(train_pool),'training_sample':len(train),'training_fraud':int(train.fraud_bool.sum()),
 'validation_rows':len(val),'test_rows':len(test),'training_duplicate_predictor_rows':int(train[FEATURES].duplicated().sum()),
 'description':df[FEATURES].describe().to_dict()})
train.index.to_series().to_csv(OUT/'training_row_ids.csv',index=False,header=['row_id'])
X=train[FEATURES].to_numpy(float); y=train.fraud_bool.to_numpy()
Xv=val[FEATURES].to_numpy(float);yv=val.fraud_bool.to_numpy()
Xt=test[FEATURES].to_numpy(float);yt=test.fraud_bool.to_numpy()
models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED)),
 'forest':RandomForestClassifier(n_estimators=80,max_depth=8,min_samples_leaf=25,max_features=0.8,class_weight='balanced',n_jobs=2,random_state=SEED)}
results={}; thresholds={};times={}
for name,model in models.items():
    log('Fitting '+name);t0=time.perf_counter();model.fit(X,y);times[name]=time.perf_counter()-t0
    sv=model.predict_proba(Xv)[:,1];pr,re,th=precision_recall_curve(yv,sv)
    f=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-15)
    threshold=float(th[np.argmax(f)]);thresholds[name]=threshold
    st=model.predict_proba(Xt)[:,1]
    results[name]={'training_seconds':times[name],'validation':metrics(yv,sv,threshold),'test':metrics(yt,st,threshold)}
    np.savez_compressed(OUT/f'{name}_test_predictions.npz',row_ids=test.index.to_numpy(),label=yt,score=st)
    joblib.dump(model,OUT/f'{name}.joblib')
save('prediction_results.json',results);save('thresholds.json',thresholds)
log('Predictive evaluation saved')

ref=train.sample(min(P['reference_sample'],len(train)),random_state=SEED+1)
scale=X[:,:len(VAR)].std(axis=0);assert np.all(scale>0)
lo=X[:,:len(VAR)].min(axis=0);hi=X[:,:len(VAR)].max(axis=0)
limits=np.unique(X[:,VAR.index('proposed_credit_limit')])
indexes={}
for key,g in ref.groupby(FIX):
    if len(g)>=P['neighbours']:
        arr=g[FEATURES].to_numpy(float)
        nn=NearestNeighbors(n_neighbors=min(P['neighbours']+10,len(g)),n_jobs=2).fit(arr[:,:len(VAR)]/scale)
        indexes[tuple(key)]=(arr,nn)
def neighbours(x):
    key=tuple(x[len(VAR):]); pair=indexes.get(key)
    if pair is None:return np.empty((0,len(FEATURES))),np.empty(0)
    arr,nn=pair;dist,idx=nn.kneighbors((x[:len(VAR)]/scale).reshape(1,-1))
    mask=dist[0]>1e-9
    return arr[idx[0][mask]][:P['neighbours']],dist[0][mask][:P['neighbours']]

pilot=stratified(val,P['pilot_per_class'],SEED+2)
pilot_dist=[]
for x in pilot[FEATURES].to_numpy(float):
    ns,ds=neighbours(x)
    if len(ds)==P['neighbours']:pilot_dist.append(ds[-1])
assert len(pilot_dist)>20
radii=np.quantile(pilot_dist,P['radius_quantiles'])
save('pilot.json',{'source_count':len(pilot),'eligible_pilot_count':len(pilot_dist),'radii':radii.tolist(),
 'quantiles':P['radius_quantiles'],'reference_rows':len(ref),'reference_groups':len(indexes),'training_scale':scale.tolist(),
 'bounds_lower':lo.tolist(),'bounds_upper':hi.tolist(),'rule':'Distance to fifth nonduplicate training reference neighbour within same age and source'})
save('execution_manifest.json',{'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),
 'protocol_sha256':hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'data_sha256':hashlib.file_digest(DATA.open('rb'),'sha256').hexdigest(),'radii':radii.tolist(),
 'training_rows':len(train),'reference_rows':len(ref),'model_features':FEATURES,
 'explanation':'TreeSHAP tree_path_dependent; RF raw class-one output equals probability',
 'started_timestamp_local':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
log('Pilot radii fixed: '+str(radii))
forest=models['forest'];exp=shap.TreeExplainer(forest,feature_perturbation='tree_path_dependent',model_output='raw')
def attrib(a):
    values=exp.shap_values(a,check_additivity=True)
    if isinstance(values,list):return values[1]
    values=np.asarray(values)
    return values[:,:,1] if values.ndim==3 else values
def generate(x,dist,local_rng):
    for attempt in range(P['maximum_directions_per_neighbour']):
        direction=local_rng.normal(size=len(VAR));direction/=np.linalg.norm(direction)
        z=x.copy();z[:len(VAR)]=x[:len(VAR)]+direction*dist*scale
        for col in P['integer_features']:
            j=VAR.index(col);z[j]=np.round(z[j])
        j=VAR.index('proposed_credit_limit');z[j]=limits[np.argmin(np.abs(limits-z[j]))]
        actual=np.linalg.norm((z[:len(VAR)]-x[:len(VAR)])/scale)
        valid=np.all(z[:len(VAR)]>=lo)&np.all(z[:len(VAR)]<=hi)
        close=abs(actual-dist)<=max(P['matching_absolute_tolerance'],P['matching_relative_tolerance']*dist)
        if valid and close and actual>1e-9:return z,actual,attempt+1
    return None,None,P['maximum_directions_per_neighbour']

audit=stratified(test,P['audit_per_class'],SEED+3)
audit.index.to_series().to_csv(OUT/'audit_row_ids.csv',index=False,header=['row_id'])
rows=[];pairs=[];recon=[];a0=attrib(audit[FEATURES].to_numpy(float));scores=forest.predict_proba(audit[FEATURES].to_numpy(float))[:,1]
base=float(np.asarray(exp.expected_value)[1]);recon.extend(np.abs(base+a0.sum(axis=1)-scores).tolist())
for ri,radius in enumerate(radii):
    log(f'Auditing radius {ri+1}/3, {len(audit)} source observations')
    for ai,(rid,row) in enumerate(audit.iterrows()):
        t0=time.perf_counter();x=row[FEATURES].to_numpy(float);ns,ds=neighbours(x)
        entry={'radius_id':ri,'radius':float(radius),'row_id':int(rid),'label':int(row.fraud_bool),'score':float(scores[ai]),
               'observed_eligible':bool(len(ds)==P['neighbours'] and ds[-1]<=radius),'paired_eligible':False}
        local=np.random.default_rng(SEED+100000*ri+int(rid))
        # Separate independent-only diagnostic at five fixed fractional radii.
        independent_success=0
        for d in np.linspace(radius*.2,radius,P['neighbours']):
            z,ad,tries=generate(x,d,local);independent_success+=z is not None
        entry['independent_only_eligible']=independent_success==P['neighbours']
        if not entry['observed_eligible']:
            entry['reason']='fewer_than_five_observed_neighbours_within_radius';entry['seconds']=time.perf_counter()-t0;rows.append(entry);continue
        generated=[];actuals=[];attempts=0
        for d in ds:
            z,ad,tries=generate(x,d,local);attempts+=tries
            if z is not None:generated.append(z);actuals.append(ad)
        entry['generation_attempts']=attempts
        if len(generated)!=P['neighbours']:
            entry['reason']='independent_distance_match_failed';entry['seconds']=time.perf_counter()-t0;rows.append(entry);continue
        gs=np.asarray(generated)
        assert np.all(gs[:,len(VAR):]==x[len(VAR):])
        assert np.all(ns[:,len(VAR):]==x[len(VAR):])
        assert np.all(np.abs(np.asarray(actuals)-ds)<=np.maximum(P['matching_absolute_tolerance'],P['matching_relative_tolerance']*ds))
        both=np.vstack([ns,gs]);a=attrib(both);s=forest.predict_proba(both)[:,1]
        recon.extend(np.abs(base+a.sum(axis=1)-s).tolist())
        k=P['neighbours'];obs=np.abs(a[:k]-a0[ai]).sum(axis=1);ind=np.abs(a[k:]-a0[ai]).sum(axis=1)
        delta_obs=np.abs(s[:k]-scores[ai]);delta_ind=np.abs(s[k:]-scores[ai])
        top=set(np.argsort(-np.abs(a0[ai]),kind='stable')[:3])
        def jac(v):
            other=set(np.argsort(-np.abs(v),kind='stable')[:3]);return len(top&other)/len(top|other)
        entry.update(paired_eligible=True,reason='included',observed_l1=float(np.median(obs)),independent_l1=float(np.median(ind)),
          paired_difference=float(np.median(ind)-np.median(obs)),observed_score_change=float(np.median(delta_obs)),
          independent_score_change=float(np.median(delta_ind)),observed_distance=float(np.mean(ds)),independent_distance=float(np.mean(actuals)),
          observed_jaccard=float(np.mean([jac(v) for v in a[:k]])),independent_jaccard=float(np.mean([jac(v) for v in a[k:]])),
          seconds=time.perf_counter()-t0)
        rows.append(entry)
        for j in range(k):
            pairs.append({'radius_id':ri,'row_id':int(rid),'label':int(row.fraud_bool),'neighbour':j,
             'observed_distance':float(ds[j]),'independent_distance':float(actuals[j]),'observed_l1':float(obs[j]),'independent_l1':float(ind[j]),
             'observed_score_change':float(delta_obs[j]),'independent_score_change':float(delta_ind[j])})
        if (ai+1)%100==0:log(f'  {ai+1} sources processed')
    pd.DataFrame(rows).to_csv(OUT/'audit_sources.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'audit_neighbours.csv',index=False)

res=pd.DataFrame(rows);summary=[];brng=np.random.default_rng(SEED+50)
for (radius_id,label),g in res.groupby(['radius_id','label']):
    eligible=g[g.paired_eligible];d=eligible.paired_difference.to_numpy(float) if len(eligible) else np.array([])
    item={'radius_id':int(radius_id),'label':int(label),'sources':len(g),'observed_eligible':int(g.observed_eligible.sum()),
      'independent_only_eligible':int(g.independent_only_eligible.sum()),'paired_eligible':len(eligible),'paired_coverage':len(eligible)/len(g),
      'mean_difference':float(d.mean()) if len(d) else None,'median_difference':float(np.median(d)) if len(d) else None}
    if len(d)>1:
        boot=brng.choice(d,size=(P['bootstrap_repetitions'],len(d)),replace=True).mean(axis=1)
        item['ci95']=np.quantile(boot,[.025,.975]).tolist()
        for col in ['observed_l1','independent_l1','observed_score_change','independent_score_change','observed_distance','independent_distance','observed_jaccard','independent_jaccard']:
            item['mean_'+col]=float(eligible[col].mean())
    summary.append(item)
save('audit_summary.json',summary)
save('verification.json',{'maximum_attribution_reconstruction_error':float(max(recon)),'explained_outputs':len(recon),
 'constant_attribution_change':0.0,'constant_explanation_max_reconstruction_error':float(np.max(np.abs(base-scores))),
 'complete_source_rows':len(res),'expected_source_rows':len(audit)*len(radii),'elapsed_seconds':time.perf_counter()-start})
joblib.dump({'model':forest,'features':FEATURES,'variable_features':VAR,'source_map':source_map,'threshold':thresholds['forest'],
 'reference':ref[FEATURES],'scale':scale,'lower':lo,'upper':hi,'radii':radii,'protocol':P},OUT/'prototype_bundle.joblib')
log('Study execution complete; all measurements saved')
