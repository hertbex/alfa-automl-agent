import os,time,json
from pathlib import Path
os.environ.update({k:'8' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
from qwen_research.tabular import prepare_data,load_frames
from qwen_research.features import build_feature_frame
from qwen_research.algorithms import prepare_and_fit,predict_proba_family,power_class_weights
from qwen_research.calibration import optimize_class_multipliers,calibrated_argmax
out=Path('work/t30/classification');out.mkdir(parents=True,exist_ok=True)
c=prepare_data('work/data/classification','attack_cat','classification',out/'config.json');c['optimize_macro_f1']=True
_,_,raw,xt,y,cat=load_frames(c)
base=['symmetric_pairs','panel_target_stats','group_numeric_stats','missing_group_stats']
params={'n_estimators':2500,'num_leaves':127,'learning_rate':.03,'min_child_samples':20,'feature_fraction':.7,'bagging_fraction':.8,'reg_lambda':5.}
rows=[]
for name,blocks in [('control',base),('C',base+['classification_v2'])]:
 start=time.monotonic();x,t,info=build_feature_frame(raw,xt,y,c,blocks)
 fit,valid=c['train_indices'],c['valid_indices']
 prep,model,it=prepare_and_fit('lightgbm','classification',params,x.iloc[fit],y.iloc[fit],x.iloc[valid],y.iloc[valid],x,t,cat,threads=8,seed=c['seed'],optimize_macro_f1=True,sample_weight=power_class_weights(y.iloc[fit],.35))
 p,classes=predict_proba_family('lightgbm','classification',model,prep.transform(x.iloc[valid]))
 mult,score,before=optimize_class_multipliers(p,y.iloc[valid],classes)
 # Optimizer score is selection score, NOT an independent quality estimate.
 r={'variant':name,'f1_raw':before,'f1_calibrated_selection':score,'iterations':it,'seconds':time.monotonic()-start,'feature_info':info}
 np.savez_compressed(out/(name+'.npz'),prediction=p,truth=y.iloc[valid].to_numpy(),classes=np.asarray(classes))
 rows.append(r);(out/'ablation.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
