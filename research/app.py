"""Local research interface for the saved bank-account fraud audit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import shap
import streamlit as st
from sklearn.neighbors import NearestNeighbors

ROOT=Path(__file__).resolve().parent;RESULTS=ROOT/'results'
st.set_page_config(page_title='Fraud explanation audit',layout='wide')
st.title('Bank account fraud explanation audit')
st.caption('Research prototype using synthetic BAF account applications. Scores and explanations are experimental diagnostics.')
if not (RESULTS/'prototype_bundle.joblib').exists():
    st.info('Run the research pipeline first to create the fitted model and evaluation results.');st.stop()
@st.cache_resource
def load():
    b=joblib.load(RESULTS/'prototype_bundle.joblib')
    e=shap.TreeExplainer(b['model'],feature_perturbation='tree_path_dependent',model_output='raw')
    return b,e
b,e=load();features=b['features'];var=b['variable_features'];ref=b['reference']
tab1,tab2,tab3=st.tabs(['Inspect an application','Experimental results','Study protocol'])
with tab1:
    st.write('Choose a synthetic reference example, or upload a CSV with the ten documented predictor columns. The reference examples are demonstration inputs, not held-out evaluation cases.')
    upload=st.file_uploader('Optional application CSV',type=['csv'])
    if upload:
        try:
            inputs=pd.read_csv(upload)
            missing=set(features)-set(inputs)
            if missing:raise ValueError('Missing columns: '+', '.join(sorted(missing)))
            if inputs['source'].dtype=='object':inputs['source']=inputs['source'].map(b['source_map'])
            inputs=inputs[features].astype(float)
            if inputs.empty:raise ValueError('The CSV must contain at least one application row.')
            if not np.isfinite(inputs.to_numpy()).all():raise ValueError('All predictor values must be valid and finite.')
            if not inputs['source'].isin(b['source_map'].values()).all():raise ValueError('The source column must use a documented application-source category.')
        except Exception as err:
            st.error(str(err));st.stop()
    else:inputs=ref.head(100).reset_index(drop=True)
    idx=st.number_input('Example row',0,max(0,len(inputs)-1),0)
    x=inputs.iloc[int(idx)].to_numpy(float)
    st.dataframe(inputs.iloc[[int(idx)]],hide_index=True)
    if st.button('Score and explain',type='primary'):
        score=float(b['model'].predict_proba(x.reshape(1,-1))[0,1])
        values=e.shap_values(x.reshape(1,-1));a=np.asarray(values)[0,:,1] if not isinstance(values,list) else values[1][0]
        st.metric('Model score',f'{score:.4f}')
        st.write('Flagged for review' if score>=b['threshold'] else 'Below the experimental review threshold')
        st.caption(f"Validation-selected threshold: {b['threshold']:.4f}. The score is not presented as a calibrated fraud probability.")
        at=pd.DataFrame({'Feature':features,'Contribution':a}).set_index('Feature').sort_values('Contribution')
        st.bar_chart(at,horizontal=True)
        group=ref[(ref['customer_age']==x[-2])&(ref['source']==x[-1])]
        if len(group)<6:st.warning('Insufficient reference support in this age and source group.')
        else:
            nn=NearestNeighbors(n_neighbors=min(6,len(group))).fit(group[var].to_numpy()/b['scale'])
            d,j=nn.kneighbors((x[:len(var)]/b['scale']).reshape(1,-1));mask=d[0]>1e-9;dist=d[0][mask][:5]
            neighbours=group.iloc[j[0][mask][:5]]
            radius=float(b['radii'][1])
            if len(dist)<5 or dist[-1]>radius:
                st.warning('The primary audit abstains: fewer than five supported neighbours within its fixed radius.')
            else:
                na=e.shap_values(neighbours.to_numpy());na=np.asarray(na)[:,:,1] if not isinstance(na,list) else na[1]
                diag=pd.DataFrame({'Distance':dist,'Attribution L1 change':np.abs(na-a).sum(axis=1),
                    'Absolute score change':np.abs(b['model'].predict_proba(neighbours.to_numpy())[:,1]-score)})
                st.dataframe(diag,hide_index=True)
                st.download_button('Download this diagnostic',diag.to_csv(index=False),'application_audit.csv','text/csv')
                st.caption('Observed-neighbour diagnostic only. The full paired independent-versus-observed experiment is available in the results tab.')
with tab2:
    prediction=json.loads((RESULTS/'prediction_results.json').read_text())
    st.subheader('Held-out detection performance')
    st.dataframe(pd.DataFrame({name:v['test'] for name,v in prediction.items()}).T)
    st.subheader('Explanation audit by class and radius')
    st.dataframe(pd.read_json(RESULTS/'audit_summary.json'))
    for name in ['audit_sources.csv','audit_neighbours.csv']:
        st.download_button('Download '+name,(RESULTS/name).read_bytes(),name,'text/csv')
with tab3:
    st.json(b['protocol'])
    st.write('Account applications are synthetic. The restricted predictor set does not represent the full BAF benchmark. No conclusions about causal explanations, customer understanding or deployment approval are made.')
