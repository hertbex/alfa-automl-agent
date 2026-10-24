import os,time,json
from pathlib import Path
os.environ.update({k:'8' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error
from qwen_research.tabular import load_frames, prepare_data
from qwen_research.features import build_feature_frame
from qwen_research.panel_history import add_panel_history
out=Path('work/t30/temporal');out.mkdir(parents=True,exist_ok=True)
c=prepare_data('work/data/regression','site_eui','regression',out/'config.json')
_,_,raw,xt,y,cat=load_frames(c)
raw['__automl_missing_count']=raw.isna().sum(axis=1);xt['__automl_missing_count']=xt.isna().sum(axis=1)
# Detect period from existing universal operator; do not hardcode dataset names.
from qwen_research.features import detect_time_column
t=detect_time_column(raw);last=raw[t].max();valid=np.flatnonzero((raw[t]==last).to_numpy());fit=np.flatnonzero((raw[t]<last).to_numpy())
c['train_indices']=fit.tolist();c['valid_indices']=valid.tolist()
rows=[]
for name,adaptive,lags,legacy in [('control',False,False,True),('exact',False,False,False),('eb',True,False,False),('history',True,True,False)]:
 started=time.monotonic();cfg=dict(c)
 if legacy: cfg['panel_key_policy']='legacy_ablation'
 x,tst,info=add_panel_history(raw,xt,y,cfg,adaptive=adaptive,lags=lags)
 model=CatBoostRegressor(iterations=2000,depth=8,learning_rate=.05,l2_leaf_reg=3,random_seed=c['seed'],thread_count=8,verbose=False,allow_writing_files=False)
 model.fit(x.iloc[fit],y.iloc[fit],cat_features=cat,eval_set=(x.iloc[valid],y.iloc[valid]),early_stopping_rounds=100)
 score=float(np.sqrt(mean_squared_error(y.iloc[valid],model.predict(x.iloc[valid]))))
 r={'variant':name,'rmse':score,'iterations':model.tree_count_,'seconds':time.monotonic()-started,'fit_rows':len(fit),'valid_rows':len(valid),'validation_period':float(last),'info':info}
 rows.append(r);(out/'ablation.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
