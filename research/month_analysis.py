from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix
p=Path(__file__).parent
months=pd.read_csv(p.parent/'data/Base.csv',usecols=['month']).month
thresholds=json.loads((p/'results/thresholds.json').read_text())
rows=[]
for name in ['logistic','forest']:
    a=np.load(p/'results'/f'{name}_test_predictions.npz')
    m=months.iloc[a['row_ids']].to_numpy()
    for month in [6,7]:
        k=m==month;y=a['label'][k];s=a['score'][k];d=s>=thresholds[name]
        tn,fp,fn,tp=confusion_matrix(y,d).ravel()
        rows.append(dict(model=name,month=month,rows=len(y),fraud=int(y.sum()),prevalence=float(y.mean()),average_precision=float(average_precision_score(y,s)),roc_auc=float(roc_auc_score(y,s)),precision=float(tp/(tp+fp)),recall=float(tp/(tp+fn)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
(p/'results/monthly_prediction_results.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
