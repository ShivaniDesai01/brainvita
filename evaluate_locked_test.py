"""BrainVita Phase 32: one-time clean held-out evaluation of locked E1.

Save beside preprocessing.py in ~/brainvita.
    python -u evaluate_locked_test.py --preflight
    python -u evaluate_locked_test.py

Preflight checks the frozen artifacts and split manifest metadata only.
The full evaluation checks the actual Testing files against the manifest,
predicts at batch size 1, applies the locked calibration and decision rule,
and saves reports. No fitting, perturbation, or threshold selection.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, log_loss,
    roc_curve, precision_recall_curve, average_precision_score)
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
LOCKDIR=ROOT/"results/deployment_final/E1_Resolution"
LOCK=LOCKDIR/"final_inference_configuration.json"
LOCK_SHA="57250a3c55b528f9364a8fbd4160da9510e50106d92c226f562abae14b5fa8c1"
DATASET=ROOT/"reconstructed_dataset"
TEST=DATASET/"Testing"
MANIFEST=ROOT/"results/dataset_reconstruction/final_dataset_manifest.csv"
OUTPUT=ROOT/"results/held_out_final/E1_Resolution"
C=["glioma","meningioma","notumor","pituitary"]
TUMOR=np.array([0,1,3])
NT=2
SEED=42
N_BOOT=10000
EXPECTED_COUNTS={"glioma":253,"meningioma":212,"notumor":248,"pituitary":261}
EXPECTED_GROUPS={"glioma":253,"meningioma":212,"notumor":139,"pituitary":257}
SPLIT_COUNTS={"Training":4552,"Validation":977,"Testing":974}


def check(ok,message):
    if not ok: raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read_json(path):return json.loads(path.read_text(encoding="utf-8"))


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def load_lock():
    check(sha(LOCK)==LOCK_SHA,"Frozen configuration hash differs from the approved lock")
    cfg=read_json(LOCK)
    check(cfg["status"]=="locked_for_held_out_evaluation" and cfg["validation_robustness_verified"],
          "Configuration not locked")
    check(cfg["selected_model"]=="results/corrective_cnn/E1_Resolution/best_model.keras"
          and cfg["preprocessing"]=="P2_Normalization" and cfg["class_order"]==C
          and cfg["batch_size"]==1 and cfg["compute_dtype"]=="float32"
          and cfg["op_determinism"] and not cfg["jit_compile"] and cfg["seed"]==SEED,
          "Inference configuration mismatch")
    check(cfg["calibration"]=="Hierarchical_Platt" and cfg["platt_slope"]>0
          and cfg["raw_tumor_threshold"]==.5
          and abs(cfg["calibrated_tumor_threshold"]-.3175007413894537)<1e-15,"Threshold mismatch")
    check(cfg["validation_robustness_result"]["image_condition_evaluations"]==11724
          and cfg["validation_robustness_result"]["binary_mismatches"]==0
          and cfg["validation_robustness_result"]["thresholded_class_mismatches"]==0,
          "Lock verification incomplete")
    check(sha(LOCKDIR/"lock_verification.json")==cfg["lock_verification_sha256"],"Lock report changed")
    check(read_json(LOCKDIR/"lock_verification.json")["status"]=="PASSED","Lock report did not pass")
    check(sha(LOCKDIR/"final_robustness_metrics.csv")==cfg["final_robustness_metrics_sha256"],"Lock metrics changed")
    model=ROOT/cfg["selected_model"];prep=ROOT/"preprocessing.py"
    helper=ROOT/cfg["calibration_helper"]
    check(sha(model)==cfg["model_sha256"],"Frozen model checksum mismatch")
    check(sha(prep)==cfg["preprocessing_sha256"],"Frozen preprocessing checksum mismatch")
    check(sha(helper)==cfg["calibration_helper_sha256"],"Frozen calibration helper checksum mismatch")
    return cfg,model,prep,helper


def relative_dataset_path(source,split,label):
    # Builder saved destination paths relative to BrainVita; also tolerate
    # absolute project-local paths or paths relative to reconstructed_dataset.
    p=Path(str(source))
    if p.is_absolute():
        check(p.is_relative_to(DATASET),"Absolute manifest destination outside dataset")
        p=p.relative_to(DATASET)
    elif p.parts and p.parts[0]==DATASET.name:
        p=Path(*p.parts[1:])
    check(len(p.parts)==3 and p.parts[:2]==(split,label)
          and p.suffix.lower() in {".jpg",".jpeg",".png"} and ".." not in p.parts,
          f"Invalid manifest destination: {source}")
    return p.as_posix()


def load_manifest():
    d=pd.read_csv(MANIFEST,dtype={"group_id":str,"sha256":str})
    needed={"new_split","class","group_id","sha256","destination_path"}
    check(needed.issubset(d.columns) and not d[list(needed)].isna().any().any(),
          "Manifest missing required metadata")
    check(len(d)==6503 and d.new_split.value_counts().to_dict()==SPLIT_COUNTS,
          "Reconstructed split counts changed")
    check(d["class"].isin(C).all() and d.sha256.str.fullmatch(r"[0-9a-fA-F]{64}").all(),
          "Invalid class or file digest")
    d["sha256"]=d.sha256.str.lower()
    check(d.group_id.nunique()==3975 and d.groupby("group_id").new_split.nunique().max()==1,
          "Candidate group overlap across partitions")
    check(d.groupby("group_id")["class"].nunique().max()==1,"Candidate group has conflicting labels")
    check(d.groupby("sha256").new_split.nunique().max()==1,"Exact hash overlap across partitions")
    d["path"]=[relative_dataset_path(p,s,c) for p,s,c in zip(d.destination_path,d.new_split,d["class"])]
    check(d.path.is_unique,"Duplicate manifest destinations")
    test=d[d.new_split=="Testing"].sort_values("path").reset_index(drop=True)
    check(test["class"].value_counts().to_dict()==EXPECTED_COUNTS,"Testing class counts changed")
    check(test.groupby("class").group_id.nunique().to_dict()==EXPECTED_GROUPS,
          "Testing candidate group counts changed")
    check(test.sha256.is_unique,"Unexpected exact duplicate in Testing")
    return test[["path","class","group_id","sha256"]].rename(columns={"class":"true_class"})


def prepare_inputs(d,cv2,preprocessing):
    check(TEST.resolve()==TEST.absolute() and TEST.is_dir(),"Testing directory redirected/missing")
    # Only the Testing tree is enumerated. Fail on unexpected images/files.
    actual=set()
    for f in TEST.rglob("*"):
        check(not f.is_symlink(),f"Symlink in Testing: {f}")
        if f.is_file():
            check(f.suffix.lower() in {".jpg",".jpeg",".png"},f"Unexpected Testing file: {f}")
            actual.add(f.relative_to(DATASET).as_posix())
    check(actual==set(d.path),"Actual Testing files differ from manifest")
    images=np.empty((len(d),224,224,3),dtype=np.float32)
    widths=[];heights=[]
    for i,(rel,digest) in enumerate(zip(d.path,d.sha256)):
        path=(DATASET/rel).resolve()
        check(path.is_relative_to(TEST.resolve()) and path.is_file(),f"Invalid Testing path: {rel}")
        check(sha(path)==digest,f"Testing file hash mismatch: {rel}")
        x=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        check(x is not None and x.ndim==2,f"Unreadable image: {rel}")
        h,w=x.shape;heights.append(h);widths.append(w)
        z=preprocessing.prepare_model_input(x,"P2_Normalization")
        check(z.shape==(224,224,3) and z.dtype==np.float32 and np.isfinite(z).all()
              and z.min()>=0 and z.max()<=255,f"Unexpected model input: {rel}")
        images[i]=z
    d["source_width"]=widths;d["source_height"]=heights
    d["source_max_dimension"]=np.maximum(widths,heights)
    d["resolution_group"]=pd.cut(d.source_max_dimension,[0,256,384,512,np.inf],
        labels=["A_<=256","B_257-384","C_385-512","D_>512"]).astype(str)
    return images


def probabilities(raw):
    raw=np.asarray(raw,dtype=np.float64)
    check(raw.ndim==2 and raw.shape[1]==4 and np.isfinite(raw).all() and
          ((raw>=0)&(raw<=1)).all() and np.allclose(raw.sum(1),1,atol=1e-6,rtol=0),
          "Invalid four-class softmax output")
    return raw/raw.sum(axis=1,keepdims=True)


def reliability(p,y):
    ids=np.minimum((np.clip(p,0,1)*10).astype(int),9)
    return pd.DataFrame([{
        "bin_low":i/10,"bin_high":(i+1)/10,"images":int((ids==i).sum()),
        "mean_probability":float(p[ids==i].mean()) if (ids==i).any() else np.nan,
        "observed_frequency":float(y[ids==i].mean()) if (ids==i).any() else np.nan
    } for i in range(10)])


def calibration_metrics(p,y):
    t=y!=NT;score=p[:,TUMOR].sum(1);pred=p.argmax(1)
    rb=reliability(score,t);rc=reliability(p.max(1),pred==y)
    ece=lambda r:float(((r.images/len(y))*(r.mean_probability-r.observed_frequency).abs()).sum())
    return dict(binary_brier=float(np.mean((score-t)**2)),binary_log_loss=float(log_loss(t,score,labels=[False,True])),
        binary_ece_10=ece(rb),binary_roc_auc=float(roc_auc_score(t,score)),
        binary_average_precision=float(average_precision_score(t,score)),
        multiclass_brier=float(np.mean(np.sum((p-np.eye(4)[y])**2,axis=1))),
        multiclass_log_loss=float(log_loss(y,p,labels=np.arange(4))),top_label_ece_10=ece(rc),
        multiclass_argmax_accuracy=float(accuracy_score(y,pred)))


def decision_metrics(y,b,cl):
    t=y!=NT
    tn,fp,fn,tp=confusion_matrix(t,b,labels=[False,True]).ravel()
    se=float(tp/(tp+fn));sp=float(tn/(tn+fp))
    return dict(images=len(y),tumor_images=int(t.sum()),notumor_images=int((~t).sum()),
        tp=int(tp),tn=int(tn),fn=int(fn),fp=int(fp),sensitivity=se,specificity=sp,
        binary_accuracy=float((t==b).mean()),binary_balanced_accuracy=(se+sp)/2,
        binary_macro_f1=float(f1_score(t,b,average="macro",zero_division=0)),
        binary_precision=float(tp/(tp+fp)) if tp+fp else 0.,
        binary_negative_predictive_value=float(tn/(tn+fn)) if tn+fn else 0.,
        thresholded_multiclass_accuracy=float(accuracy_score(y,cl)),
        thresholded_multiclass_ba=float(balanced_accuracy_score(y,cl)),
        thresholded_multiclass_macro_f1=float(f1_score(y,cl,labels=np.arange(4),average="macro",zero_division=0)))


def bootstrap(d,y,b,cl,cal_p):
    """Image-weighted percentile intervals, resampling candidate groups within true class.
    Conditional on this fixed model and observed dataset; not patient-level inference.
    AUC handles ties with their half-weight convention.
    """
    t=y!=NT;q=cal_p[:,TUMOR].sum(1);n=len(y)
    groups=d.group_id.to_numpy()
    strata=[]
    for k in range(4):
        indices=np.flatnonzero(y==k)
        ids,unique=pd.factorize(groups[indices],sort=True)
        strata.append((indices,ids,len(unique)))
    onehot=np.eye(4)[y];predhot=np.eye(4)[cl]
    confusion_features=(onehot[:,:,None]*predhot[:,None,:]).reshape(n,16)
    score_order=np.argsort(q,kind="stable")
    starts=np.r_[0,1+np.flatnonzero(np.diff(q[score_order])!=0)]
    tt=t[score_order]
    rng=np.random.default_rng(SEED);chunks=[]
    brier=(q-t)**2
    nll=np.where(t,-np.log(np.clip(q,1e-15,1)),-np.log(np.clip(1-q,1e-15,1)))
    with threadpool_limits(limits=1):
        for start in range(0,N_BOOT,250):
            m=min(250,N_BOOT-start);w=np.zeros((m,n),dtype=np.float64)
            for ix,ids,k in strata:
                w[:,ix]=rng.multinomial(k,np.full(k,1/k),size=m)[:,ids]
            total=w.sum(1);positives=w@t;negatives=w@(~t)
            tp=w@(t&b);tn=w@(~t&~b);fn=positives-tp;fp=negatives-tn
            cm=(w@confusion_features).reshape(m,4,4)
            diag=np.diagonal(cm,axis1=1,axis2=2)
            row=cm.sum(2);col=cm.sum(1)
            f1=np.divide(2*diag,row+col,out=np.zeros_like(diag),where=row+col>0).mean(1)
            sw=w[:,score_order]
            pos=np.add.reduceat(sw*tt,starts,axis=1);neg=np.add.reduceat(sw*(~tt),starts,axis=1)
            auc=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)/(positives*negatives)
            bf1=(np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=2*tp+fp+fn>0)+
                 np.divide(2*tn,2*tn+fp+fn,out=np.zeros_like(tn),where=2*tn+fp+fn>0))/2
            chunks.append(np.column_stack([tp/positives,tn/negatives,(tp+tn)/total,
                (tp/positives+tn/negatives)/2,bf1,diag.sum(1)/total,(diag/row).mean(1),f1,
                auc,(w@brier)/total,(w@nll)/total]))
    arr=np.concatenate(chunks)
    names=["sensitivity","specificity","binary_accuracy","binary_balanced_accuracy","binary_macro_f1",
           "thresholded_multiclass_accuracy","thresholded_multiclass_ba","thresholded_multiclass_macro_f1",
           "binary_roc_auc","binary_brier","binary_log_loss"]
    base=decision_metrics(y,b,cl)|calibration_metrics(cal_p,y)
    ci=np.percentile(arr,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(metric=names,estimate=[base[k] for k in names],
                             lower_95=ci[0],upper_95=ci[1],bootstrap_draws=N_BOOT))


def subgroup_metrics(d,y,b,cl):
    rows=[];t=y!=NT
    for label,series in [("resolution_group",d.resolution_group),("true_class",d.true_class)]:
        for g in sorted(series.unique()):
            m=(series==g).to_numpy();tp=int((m&t&b).sum());fn=int((m&t&~b).sum())
            tn=int((m&~t&~b).sum());fp=int((m&~t&b).sum())
            rows.append(dict(group_type=label,group=g,images=int(m.sum()),candidate_groups=d.loc[m,"group_id"].nunique(),
                tumors=tp+fn,notumor=tn+fp,tp=tp,tn=tn,fn=fn,fp=fp,
                sensitivity=tp/(tp+fn) if tp+fn else np.nan,
                specificity=tn/(tn+fp) if tn+fp else np.nan,
                thresholded_multiclass_accuracy=float((cl[m]==y[m]).mean())))
    return pd.DataFrame(rows)


def plots(out,y,b,cl,raw_p,cal_p):
    t=y!=NT;fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for ax,title,cm,labels in [
        (axs[0],"Binary decisions",confusion_matrix(t,b,labels=[False,True]),["No tumor","Tumor"]),
        (axs[1],"Thresholded four-class decisions",confusion_matrix(y,cl,labels=np.arange(4)),C)]:
        ax.imshow(cm,cmap="Purples")
        ax.set_xticks(np.arange(len(labels)),labels,rotation=35,ha="right")
        ax.set_yticks(np.arange(len(labels)),labels)
        ax.set(xlabel="Predicted",ylabel="Dataset label",title=title)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                        color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.savefig(out/"confusion_matrices.png",dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for p,label,color in [(raw_p,"Raw","#65758a"),(cal_p,"Calibrated","#6b3cc9")]:
        q=p[:,TUMOR].sum(1)
        fpr,tpr,_=roc_curve(t,q);pr,rec,_=precision_recall_curve(t,q)
        axs[0].plot(fpr,tpr,label=f"{label} AUC {roc_auc_score(t,q):.4f}",color=color)
        axs[1].plot(rec,pr,label=f"{label} AP {average_precision_score(t,q):.4f}",color=color)
    axs[0].plot([0,1],[0,1],":",color="#aaa")
    axs[0].set(xlabel="False-positive rate",ylabel="True-positive rate",title="Binary ROC (ranking only)")
    axs[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall (ranking only)")
    for ax in axs:ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.savefig(out/"roc_pr_curves.png",dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for ax,kind,title in zip(axs,["binary","confidence"],["Tumor probability","Top-label confidence"]):
        ax.plot([0,1],[0,1],"--",color="#aaa",label="Perfect calibration")
        for p,label,color in [(raw_p,"Raw","#65758a"),(cal_p,"Calibrated","#6b3cc9")]:
            r=reliability(p[:,TUMOR].sum(1),t) if kind=="binary" else reliability(p.max(1),p.argmax(1)==y)
            r=r[r.images>0]
            ax.plot(r.mean_probability,r.observed_frequency,color=color,alpha=.8,label=label)
            ax.scatter(r.mean_probability,r.observed_frequency,s=15+150*r.images/len(y),color=color)
        ax.set(xlim=(0,1),ylim=(0,1),title=title,xlabel="Mean predicted probability",ylabel="Observed frequency")
        ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.suptitle("Clean held-out calibration (10 equal-width bins)")
    fig.savefig(out/"reliability_diagrams.png",dpi=180);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight",action="store_true",help="Check frozen artifacts and metadata without accessing Testing image files")
    args=ap.parse_args()
    conf,model_path,prep_path,helper=load_lock()
    d=load_manifest();manifest_hash=sha(MANIFEST)
    print("="*65)
    print("BRAINVITA - LOCKED HELD-OUT TEST EVALUATION")
    print("Configuration SHA256:",LOCK_SHA)
    print("Model:",conf["selected_model"])
    print("Calibrated threshold:",repr(conf["calibrated_tumor_threshold"]))
    print("Manifest:",len(d),"Testing images;",d.group_id.nunique(),"candidate groups")
    print("Group and exact-file hash partition independence: PASSED (manifest metadata)")
    if args.preflight:
        print("PREFLIGHT PASSED. No Testing image files accessed.")
        return
    check(not list(OUTPUT.glob("run_*/summary.json")),
          "A completed held-out evaluation already exists. Preserve it; do not repeatedly evaluate or tune.")
    import cv2
    import tensorflow as tf
    import preprocessing
    check(sha(Path(preprocessing.__file__))==conf["preprocessing_sha256"] and
          list(preprocessing.CLASSES)==C and preprocessing.IMAGE_SIZE==224,"Preprocessing import mismatch")
    check(tf.__version__==conf["tensorflow"] and cv2.__version__==conf["opencv"],
          "TensorFlow/OpenCV versions differ from verified deployment environment")
    gpus=tf.config.list_physical_devices("GPU")
    check(bool(gpus),"GPU not detected; use original inference environment")
    for gpu in gpus:tf.config.experimental.set_memory_growth(gpu,True)
    tf.keras.utils.set_random_seed(SEED);tf.config.experimental.enable_op_determinism()
    check(tf.keras.mixed_precision.global_policy().name=="float32","Float32 required")
    spec=importlib.util.spec_from_file_location("frozen_calibration",helper)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    out=OUTPUT/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"configuration.json",dict(frozen_configuration=conf,frozen_config_sha256=LOCK_SHA,
        test_manifest_sha256=manifest_hash,test_images=len(d),test_groups=int(d.group_id.nunique()),
        bootstrap_draws=N_BOOT,bootstrap_seed=SEED,tf=tf.__version__,cv2=cv2.__version__,
        numpy=np.__version__,gpu=[str(tf.config.experimental.get_device_details(g)) for g in gpus],
        scope="clean Testing partition only; no fitting, threshold optimization or test perturbations"))
    print("Verifying Testing files and preparing clean model inputs...",flush=True)
    x=prepare_inputs(d,cv2,preprocessing)
    digest=hashlib.sha256(memoryview(x).cast("B")).hexdigest()
    print("All 974 Testing image hashes verified.")
    print("Test input SHA256:",digest)
    model=tf.keras.models.load_model(model_path,compile=False)
    model.jit_compile=False;model.run_eagerly=False
    check(tuple(model.input_shape[1:])==(224,224,3) and model.output_shape[-1]==4
          and str(model.compute_dtype)=="float32","Model shape/precision mismatch")
    ds=tf.data.Dataset.from_tensor_slices(x).batch(1,drop_remainder=False).prefetch(tf.data.AUTOTUNE)
    start=time.perf_counter()
    raw=np.asarray(model.predict(ds,verbose=1));elapsed=time.perf_counter()-start
    del ds,x
    check(raw.shape==(974,4),"Testing output shape mismatch")
    raw_p=probabilities(raw);result=mod.calibrated_prediction(raw,conf)
    cal_p=probabilities(result["probabilities"]);b=result["binary_prediction"]
    cl=np.array([C.index(c) for c in result["predicted_class"]])
    y=d.true_class.map({c:i for i,c in enumerate(C)}).to_numpy();t=y!=NT
    # Diagnostic equivalence only. The frozen calibrated decision remains authoritative.
    raw_binary=(1-raw[:,NT])>=.5
    raw_class=np.where(raw_binary,TUMOR[raw_p[:,TUMOR].argmax(1)],NT)
    raw_cmp=decision_metrics(y,raw_binary,raw_class)
    final_metrics=decision_metrics(y,b,cl)
    p=d.copy()
    for j,c in enumerate(C):p["raw_prob_"+c]=raw[:,j];p["calibrated_prob_"+c]=cal_p[:,j]
    p["raw_tumor_probability"]=result["raw_tumor_probability"]
    p["calibrated_tumor_probability"]=result["tumor_probability"]
    p["raw_argmax_class"]=np.array(C)[raw.argmax(1)];p["calibrated_argmax_class"]=np.array(C)[cal_p.argmax(1)]
    p["raw_binary_prediction"]=raw_binary.astype(int);p["binary_prediction"]=b.astype(int)
    p["raw_thresholded_class"]=np.array(C)[raw_class];p["predicted_class"]=result["predicted_class"]
    p["binary_true"]=t.astype(int);p["false_negative"]=t&~b;p["false_positive"]=~t&b
    p["thresholded_class_error"]=cl!=y;p["binary_decision_mismatch"]=raw_binary!=b
    p.to_csv(out/"test_predictions.csv",index=False)
    p.loc[p.false_negative].to_csv(out/"false_negatives.csv",index=False)
    p.loc[p.false_positive].to_csv(out/"false_positives.csv",index=False)
    p.loc[p.thresholded_class_error].to_csv(out/"multiclass_errors.csv",index=False)
    pd.DataFrame(confusion_matrix(y,cl,labels=np.arange(4)),index=C,columns=C).to_csv(out/"multiclass_confusion_matrix.csv")
    pd.DataFrame(confusion_matrix(t,b,labels=[False,True]),index=["notumor","tumor"],columns=["notumor","tumor"]).to_csv(out/"binary_confusion_matrix.csv")
    for name,truth,pred,labels,titles in [
        ("multiclass",y,cl,np.arange(4),C),("binary",t,b,[False,True],["notumor","tumor"])]:
        pd.DataFrame(classification_report(truth,pred,labels=labels,target_names=titles,
            output_dict=True,zero_division=0)).T.to_csv(out/f"{name}_report.csv")
    cal_metrics=[]
    for label,q in [("raw",raw_p),("calibrated",cal_p)]:
        cal_metrics.append(dict(method=label,**calibration_metrics(q,y)))
        for kind,s,truth in [("binary",q[:,TUMOR].sum(1),t),("top_label",q.max(1),q.argmax(1)==y)]:
            reliability(s,truth).to_csv(out/f"{label}_{kind}_reliability_bins.csv",index=False)
    pd.DataFrame(cal_metrics).to_csv(out/"calibration_metrics.csv",index=False)
    subgroup_metrics(d,y,b,cl).to_csv(out/"subgroup_metrics.csv",index=False)
    print("Computing 10,000 class-stratified candidate-group bootstrap confidence intervals...",flush=True)
    ci=bootstrap(d,y,b,cl,cal_p);ci.to_csv(out/"group_bootstrap_confidence_intervals.csv",index=False)
    plots(out,y,b,cl,raw_p,cal_p)
    # Integrity recheck after evaluation, before marking complete.
    for file,want in [(LOCK,LOCK_SHA),(model_path,conf["model_sha256"]),(prep_path,conf["preprocessing_sha256"]),
                      (helper,conf["calibration_helper_sha256"]),(MANIFEST,manifest_hash)]:
        check(sha(file)==want,f"Frozen artifact changed during evaluation: {file}")
    summary=dict(status="COMPLETED",completed_utc=datetime.now(timezone.utc).isoformat(),
        test_images=len(d),candidate_groups=int(d.group_id.nunique()),
        test_input_sha256=digest,lock_sha256=LOCK_SHA,inference_seconds=elapsed,
        final_metrics=final_metrics,raw_original_threshold_metrics=raw_cmp,
        calibration_metrics=cal_metrics,
        raw_vs_locked_binary_mismatches=int((raw_binary!=b).sum()),
        raw_vs_locked_thresholded_class_mismatches=int((raw_class!=cl).sum()),
        raw_argmax_multiclass_accuracy=float(accuracy_score(y,raw.argmax(1))),
        raw_argmax_multiclass_ba=float(balanced_accuracy_score(y,raw.argmax(1))),
        confidence_interval_method="10000 percentile bootstrap draws, candidate duplicate groups resampled within true classes, image-weighted metrics",
        validation_reference=conf["validation_robustness_result"],
        caveats=["Internal reconstructed testing partition; not external clinical validation.",
            "Candidate duplicate groups are not verified patients. CIs conditional on fixed trained model, dataset and group assignments.",
            "Calibration selected using validation data; test results must not be used to modify the frozen configuration.",
            "Resolution subgroup estimates are descriptive, especially for small subgroups.",
            "Not for clinical diagnosis. No model training, calibration fitting or threshold optimization."])
    write_json(out/"summary.json",summary)
    print("\n"+"="*65)
    print("HELD-OUT TEST EVALUATION COMPLETED")
    print("Images:",len(d),"Candidate groups:",d.group_id.nunique())
    for k,v in final_metrics.items():
        if k not in {"images","tumor_images","notumor_images"}:
            print(f"{k}: {v:.6f}" if isinstance(v,float) else f"{k}: {v}")
    print("Raw argmax multiclass BA:",f"{summary['raw_argmax_multiclass_ba']:.6f}")
    print("Binary ROC-AUC:",f"{cal_metrics[1]['binary_roc_auc']:.6f}")
    print("Raw vs calibrated binary Brier:",f"{cal_metrics[0]['binary_brier']:.6f}",f"{cal_metrics[1]['binary_brier']:.6f}")
    print("Raw vs calibrated binary ECE:",f"{cal_metrics[0]['binary_ece_10']:.6f}",f"{cal_metrics[1]['binary_ece_10']:.6f}")
    print("Raw-vs-locked decision mismatches:",summary["raw_vs_locked_binary_mismatches"],"/",summary["raw_vs_locked_thresholded_class_mismatches"])
    print("\nGROUP-AWARE 95% CONFIDENCE INTERVALS")
    print(ci[["metric","estimate","lower_95","upper_95"]].round(6).to_string(index=False))
    print("Reports saved to:",out)
    print("No fitting, threshold optimization or model modification. Do not tune using these results.")
    print("="*65)


if __name__=="__main__":main()
