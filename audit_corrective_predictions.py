from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
r=Path(__file__).resolve().parent/"results"
c=r/"corrective_cnn"
m=pd.read_csv(r/"acquisition_audit/screening/acquisition_features.csv")
m=m.loc[m.split=="Validation"].set_index("path",verify_integrity=True).sort_index()
classes=["glioma","meningioma","notumor","pituitary"]
def check(x,msg):
    if not x: raise ValueError(msg)
check(len(m)==977 and m["class"].value_counts().to_dict()==dict(zip(classes,[253,213,249,262])),"Metadata counts")
check(all(p.split("/")[:2]==["Validation",v] for p,v in m["class"].items()),"Path labels")
z=m.max_dimension
check((z==m[["width","height"]].max(axis=1)).all() and (z>0).all(),"Dimensions")
ref=pd.read_csv(c/"cnn_comparison.csv").set_index("pipeline",verify_integrity=True)
rows=[]; changes=[]
wide=m[["class","max_dimension","resolution_group"]].copy()
y=m["class"]!="notumor"
for name in ["E0_Baseline","E1_Resolution","E2_Intensity","E3_Combined"]:
    d=pd.read_csv(c/name/"validation_predictions.csv").set_index("path",verify_integrity=True).sort_index()
    check(d.index.equals(m.index) and not d.isna().any().any(),name+" paths/missing")
    p=d[["prob_"+x for x in classes]].to_numpy()
    t=d.tumor_probability
    check(((p>=0)&(p<=1)).all() and np.allclose(p.sum(1),1,atol=2e-6,rtol=0),name+" probabilities")
    check(t.between(0,1).all() and np.allclose(t,1-p[:,2],atol=2e-6,rtol=0),name+" scores")
    a=d.true_class;b=d.predicted_class; q=t>=.5
    check((a==m["class"]).all() and (b==np.array(classes)[p.argmax(1)]).all(),name+" classes")
    check((d.binary_true==y.astype(int)).all() and (d.binary_prediction==q.astype(int)).all(),name+" binary")
    metrics=dict(multiclass_accuracy=(a==b).mean(),multiclass_balanced_accuracy=balanced_accuracy_score(a,b),multiclass_macro_f1=f1_score(a,b,average="macro"),binary_accuracy=(y==q).mean(),binary_balanced_accuracy=balanced_accuracy_score(y,q),binary_macro_f1=f1_score(y,q,average="macro"),binary_roc_auc=roc_auc_score(y,t),sensitivity=q[y].mean(),specificity=(~q[~y]).mean(),false_negatives=(y&~q).sum(),false_positives=(~y&q).sum())
    for k,v in metrics.items():
        check(abs(v-ref.loc[name,k])<1e-9,f"{name} {k}: {v} vs {ref.loc[name,k]}")
    e=name[:2]; print(e,"PASS: 977 matched paths and 11 metrics")
    wide[e+"_score"]=t;wide[e+"_class"]=b
    for g,h in {"all":z>0,"<=256":z<=256,">256":z>256}.items():
        rows.append(dict(model=e,group=g,tumors=int((h&y).sum()),FN=int((h&y&~q).sum()),FP=int((h&~y&q).sum()),sensitivity=q[h&y].mean(),specificity=(~q[h&~y]).mean()))
    errors={"FN":y&~q,"FP":~y&q,"multiclass":a!=b}
    if e=="E0": base=errors
    else:
        for k,v in errors.items():
            u=base[k]
            changes.append(dict(model=e,error=k,persistent=int((u&v).sum()),recovered=int((u&~v).sum()),new=int((~u&v).sum())))
scores=wide.filter(regex="_score$")
fn=wide.loc[y&(scores<.5).any(axis=1),["max_dimension",*scores.columns]]
out=r/"corrective_audit";out.mkdir(exist_ok=True)
for key,frame in [("resolution",pd.DataFrame(rows)),("transitions",pd.DataFrame(changes)),("false_negatives",fn),("matched",wide)]:
    frame.to_csv(out/(key+".csv"),index=key in ("false_negatives","matched"))
    if key!="matched": print(key,frame.round(5).to_string(index=key=="false_negatives"),sep="\n")
print("Saved:",out)
