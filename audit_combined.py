from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parent/'results'
s=r/'statistical_vulnerability'; out=r/'corrective_audit'
def read(p):
 d=pd.read_csv(p).set_index('path'); assert d.index.is_unique and not d.index.hasnans,p
 return d.sort_index()
f=read(r/'acquisition_audit/screening/acquisition_features.csv'); f=f[f.split=='Validation'].copy()
x=read(out/'matched.csv'); assert len(x)==977 and x.index.equals(f.index)
for col in ['class','max_dimension']: assert x[col].equals(f[col]),col
cols=['mean','std','white_pct','peripheral_white_pct']; flags=['high_mean','high_std','high_white','high_peripheral']
t=pd.read_csv(s/'training_thresholds.csv',index_col=0).loc[cols,'p95']; assert np.isfinite(t).all() and np.isfinite(f[cols]).all().all()
x[flags]=f[cols].gt(t,axis=1).to_numpy(); low=x.max_dimension<=256; x['low_resolution']=low; high=x[flags].any(axis=1)
groups=['A_Neither','B_Low_resolution_only','C_Extreme_intensity_only','D_Both']
x['acquisition_group']=np.array(groups)[low.astype(int)+2*high.astype(int)]
old=pd.read_csv(s/'combined_acquisition_failures.csv'); ref=pd.read_csv(s/'combined_acquisition_performance.csv'); assert len(old)==19 and len(ref)==12
for c in flags+['low_resolution','acquisition_group']:
 assert (x.loc[old.path,c].to_numpy()==old[c].to_numpy()).all(),c
print('19 historical failure records: group and flags PASS')
def summary(name,score,pred):
 assert score.index.equals(x.index) and pred.index.equals(x.index) and score.between(0,1).all() and pred.notna().all()
 rows=[]
 for g,a in x.groupby('acquisition_group'):
  y=a['class']!='notumor'; p=score.loc[a.index]; b=p>=.5
  rows.append(dict(pipeline=name,group=g,images=len(a),tumors=y.sum(),notumor=(~y).sum(),TP=(y&b).sum(),TN=(~y&~b).sum(),FN=(y&~b).sum(),FP=(~y&b).sum(),sensitivity=100*b[y].mean(),specificity=100*(~b[~y]).mean(),multiclass_accuracy=100*(pred.loc[a.index]==a['class']).mean(),mean_tumor_score_positive=p[y].mean(),mean_tumor_score_negative=p[~y].mean()))
 return pd.DataFrame(rows)
for name,expected in ref.groupby('pipeline'):
 d=read(r/'controlled_cnn'/name/'validation_predictions.csv'); assert d.index.equals(x.index) and d.true_class.equals(x['class'])
 actual=summary(name,d.tumor_probability,d.predicted_class)
 expected=expected.sort_values('group'); assert actual.group.tolist()==expected.group.tolist()
 for c in actual.columns[2:]: np.testing.assert_allclose(actual[c],expected[c],rtol=0,atol=1e-6,err_msg=name+' '+c)
 misses=d[(d.binary_true==1)&(d.tumor_probability<.5)]; assert sorted(misses.index)==sorted(old.loc[old.pipeline==name,'path'])
 print(name,'historical metrics and FN paths PASS')
models=['E0','E1','E2','E3']; result=pd.concat([summary(m,x[m+'_score'],x[m+'_class']) for m in models]); print(result.round(5).to_string(index=False))
result.to_csv(out/'combined_metrics.csv',index=False); x.to_csv(out/'combined_matched.csv'); print('Saved:',out)
