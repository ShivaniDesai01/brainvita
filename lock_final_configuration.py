"""BrainVita: freeze E1 at the original operating point with fixed calibration.
Save next to preprocessing.py. Run: python -u lock_final_configuration.py
No TensorFlow, model inference, image access, fitting or test-partition access.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
CAL = ROOT / "results/deployment_calibration/E1_Resolution"
AUDIT_ROOT = ROOT / "results/calibrated_robustness/E1_Resolution/full"
DEFAULT_AUDIT = AUDIT_ROOT / "run_20261227_135724_800696"
OUTPUT = ROOT / "results/deployment_final/E1_Resolution"
C = ["glioma","meningioma","notumor","pituitary"]
FILES = {
    "calibration_configuration.json":"5294e8b138d3b73a48f301d6f975e334ea24c4fb207fb8a3a14f5b4da2633bf8",
    "calibration_inference.py":"2fcad96f35f94237e90a6e2263501959386d6f93239154a2d9f6f20ba62ae851",
    "calibration_predictions.csv":"5222aefba5924b1ac2de31d8cf165c220ddb0efbac64632ceca2fa752c5c4706",
}
# Original FN, FP; rejected candidate FN, FP from completed full audit.
COUNTS = {
    "R0_Baseline":(5,18,5,15), "R1_Mild_Blur":(5,14,7,11),
    "R2_Moderate_Blur":(6,11,9,10), "R3_Low_Brightness":(5,19,6,19),
    "R4_High_Brightness":(5,16,6,14), "R5_Low_Contrast":(6,18,8,17),
    "R6_High_Contrast":(5,14,7,12), "R7_Gaussian_Noise":(4,20,5,18),
    "R8_Low_Resolution":(7,11,9,11), "R9_JPEG_Compression":(6,16,11,13),
    "R10_Border_Masking":(6,11,7,6), "R11_Combined":(4,18,5,17),
}
EXPECTED_INPUTS = {
    "R0_Baseline":"df6193ec780b861d7596611165b5d3ca3e161da2c8f71e9b48947f6b0720efe4",
    "R1_Mild_Blur":"ce67332d25c04501ddd025949712c8b3eefeb2832be78b3dc4114db013106584",
    "R2_Moderate_Blur":"fd51bfa0125941d70d3d99d8b6bec10d21480169121d74a85355eea5b9efa5c5",
    "R3_Low_Brightness":"bc4f5ceb0da4a114936f8cdc5271b6c67c2fc0972904f808b6537b1c612a016d",
    "R4_High_Brightness":"6d7bdb43dc06e78e0f214bef97b265dcaea745fea8c6134901183b0b86df9a86",
    "R5_Low_Contrast":"b80bab4d881984eb95b4dda653cc648e84aa49a27891f3ae80bd4210a3c4259a",
    "R6_High_Contrast":"4b80fa44cc45302bc282982ea33eb5159e13724c76b5f9cea53505dfaa5d40af",
    "R7_Gaussian_Noise":"998e3354ecdf3ee5b968205fe3b6c2ff3f9e7e12af6b53a025597981d2341105",
    "R8_Low_Resolution":"8c62b61c8e06786e8e96e99ffef711083cd863105393cad83cb46e770ce6a5dd",
    "R9_JPEG_Compression":"06fee7b0e9ff6dc1aee6d8a5742895cb36f31baf48f2e8ee1fcc47b9f28a5623",
    "R10_Border_Masking":"b29c13490ab48563f745b963edd8f25a70a94252a6ffd6b59de069fe84103aa2",
    "R11_Combined":"dbd0dd7c3f190dd53a1ea38315997a0e3849f46131f1d965de294671d1b96022",
}


def check(ok,msg):
    if not ok: raise RuntimeError(msg)


def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def readjson(p): return json.loads(p.read_text())


def newjson(p,obj):
    with p.open("x",encoding="utf-8") as f: json.dump(obj,f,indent=2,allow_nan=False);f.write("\n")


def verify_condition(d, manifest, condition, old, final, calibrate):
    check(len(d)==d.path.nunique()==977 and d.condition.eq(condition).all(),"Invalid prediction rows")
    check(d.path.str.startswith("Validation/").all(),"Non-validation prediction path")
    check(d[["path","true_class","group_id"]].equals(manifest[["path","true_class","group_id"]]),
          "Path/label/group mismatch")
    check(np.array_equal(d.original_index,np.arange(977)),"Manifest order changed")
    raw=d[["model_prob_"+c for c in C]].to_numpy(dtype=np.float32)
    t=d.true_class.to_numpy()!="notumor"
    a=calibrate(raw,old); b=calibrate(raw,final)
    check(np.allclose(a["probabilities"],d[["calibrated_prob_"+c for c in C]],atol=1e-6,rtol=0),
          "Calibrated probability replay mismatch")
    check(np.array_equal(a["probabilities"],b["probabilities"]),"Calibration changed")
    check(np.array_equal(a["binary_prediction"].astype(int),d.calibrated_binary_prediction),
          "Rejected threshold replay mismatch")
    check(np.array_equal(a["predicted_class"],d.calibrated_thresholded_class),"Rejected class mismatch")
    orig=(1-raw[:,2])>=.5
    check(np.array_equal(orig.astype(int),d.original_binary_prediction),"Original decision replay mismatch")
    check(np.array_equal(orig,b["raw_tumor_probability"]>=.5),"Normalized raw decision mismatch")
    locked=b["binary_prediction"]
    check(np.array_equal(locked,orig),"Restored calibrated decision differs from original")
    check(np.array_equal(b["predicted_class"],d.original_thresholded_class),"Restored subtype decision differs")
    fn=int((t&~locked).sum());fp=int((~t&locked).sum())
    rf=int((t&~a["binary_prediction"]).sum());rp=int((~t&a["binary_prediction"]).sum())
    check((fn,fp,rf,rp)==COUNTS[condition],"Previously reported counts mismatch")
    added=t&orig&~a["binary_prediction"];recovered=~t&orig&~a["binary_prediction"]
    check(np.array_equal(added,d.additional_fn_candidate_vs_original.to_numpy(dtype=bool)) and
          np.array_equal(recovered,d.recovered_fp_candidate_vs_original.to_numpy(dtype=bool)),
          "Error transition flags mismatch")
    se=float(1-fn/t.sum());sp=float(1-fp/(~t).sum())
    return dict(condition=condition,images=len(d),fn=fn,fp=fp,
        sensitivity=se,specificity=sp,binary_balanced_accuracy=(se+sp)/2,
        thresholded_multiclass_accuracy=float(np.mean(b["predicted_class"]==d.true_class)),
        thresholded_multiclass_ba=float(np.mean([np.mean(b["predicted_class"][d.true_class==c]==c) for c in C])),
        binary_brier=float(np.mean((b["tumor_probability"]-t)**2)),
        binary_mismatches=0,thresholded_class_mismatches=0,
        rejected_candidate_additional_fn=int(added.sum()),rejected_candidate_recovered_fp=int(recovered.sum())),set(d.loc[t&~locked,"path"]),set(d.loc[added,"path"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-dir",type=Path,default=DEFAULT_AUDIT)
    args=ap.parse_args()
    path=args.audit_dir.resolve()
    check(path.is_relative_to(AUDIT_ROOT.resolve()),"Expected full validation robustness run")
    for name,digest in FILES.items(): check(sha(CAL/name)==digest,f"Changed calibration artifact: {name}")
    old=readjson(CAL/"calibration_configuration.json")
    check(old["selected_model"]=="results/corrective_cnn/E1_Resolution/best_model.keras",
          "Unexpected model path")
    check(old["class_order"]==C and old["batch_size"]==1 and old["preprocessing"]=="P2_Normalization"
          and old["compute_dtype"]=="float32" and old["op_determinism"] and not old["jit_compile"]
          and old["calibration"]=="Hierarchical_Platt" and old["platt_slope"]>0,"Wrong inference protocol")
    check(sha(ROOT/old["selected_model"])==old["model_sha256"],"Changed model")
    check(sha(ROOT/"preprocessing.py")==old["preprocessing_sha256"],"Changed preprocessing")
    spec=importlib.util.spec_from_file_location("calibrator",CAL/"calibration_inference.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    final=dict(old)
    final["status"]="locked_for_held_out_evaluation"
    final["raw_tumor_threshold"]=.5
    final["calibrated_tumor_threshold"]=float(np.exp(-np.logaddexp(0.,-old["platt_intercept"])))
    final["calibration_helper"]=str((CAL/"calibration_inference.py").relative_to(ROOT))
    final["calibration_helper_sha256"]=FILES["calibration_inference.py"]
    final["source_calibration_configuration_sha256"]=FILES["calibration_configuration.json"]
    final["original_design_sensitivity_floor"]=final.pop("design_sensitivity_floor")
    final["threshold_selection_reason"]="Reject clean-optimized threshold after 21 additional FN events in 8 distinct tumor images under validation perturbations; restore original raw 0.5 and retain probability calibration."
    final["rejected_threshold"]={"raw":old["raw_tumor_threshold"],"calibrated":old["calibrated_tumor_threshold"],
        "additional_false_negative_events":21,"unique_additional_false_negative_images":8,
        "recovered_false_positive_events":23}
    final["caveats"]=[x for x in old["caveats"] if not x.startswith("Threshold is provisional")]
    final["caveats"].append("Locked for research evaluation, not clinical use. Do not tune using held-out results.")
    rep=readjson(path/"summary.json");cfg=readjson(path/"configuration.json")
    check(rep["scope"]=="full_validation" and rep["status"]=="COMPLETE_REVIEW_REQUIRED" and
          rep["validation_images"]==977 and rep["conditions"]==12,"Expected completed full audit")
    check(cfg["scope"]=="Validation" and not cfg["smoke_test"] and cfg["batch_size"]==1 and
          cfg["conditions"]==list(COUNTS) and cfg["calibration"]==old,"Audit config mismatch")
    check(readjson(path/"input_hashes.json")==EXPECTED_INPUTS,"Historical input hashes differ")
    check(readjson(path/"baseline_verification.json")["pass_"],"Baseline replay failed")
    manifest=pd.read_csv(CAL/"calibration_predictions.csv",dtype={"group_id":str})
    check(len(manifest)==manifest.path.nunique()==977 and manifest.group_id.nunique()==863,
          "Invalid manifest")
    check(manifest.true_class.value_counts().to_dict()=={"glioma":253,"meningioma":213,"notumor":249,"pituitary":262},
          "Wrong class counts")
    rows=[];ever=set();extra=set();source={}
    for condition in COUNTS:
        f=path/f"{condition}_predictions.csv";d=pd.read_csv(f,dtype={"group_id":str})
        m,miss,add=verify_condition(d,manifest,condition,old,final,mod.calibrated_prediction)
        rows.append(m);ever.update(miss);extra.update(add);source[f.name]=sha(f)
        print(f"{condition:25s} FN={m['fn']:2d} FP={m['fp']:2d}  binary/class mismatches=0",flush=True)
    df=pd.DataFrame(rows)
    check(df.images.sum()==11724 and df.fn.sum()==64 and len(ever)==9,"Retained-threshold totals differ")
    check(df.rejected_candidate_additional_fn.sum()==rep["additional_fn_events_candidate_vs_original"]==21
          and len(extra)==rep["unique_additional_fn_images"]==8
          and df.rejected_candidate_recovered_fp.sum()==rep["recovered_fp_events_candidate_vs_original"]==23,
          "Rejected-threshold totals differ")
    pert=df.iloc[1:]
    final["lock_timestamp_utc"]=datetime.now(timezone.utc).isoformat()
    final["source_robustness_run"]=str(path.relative_to(ROOT))
    final["source_robustness_summary_sha256"]=sha(path/"summary.json")
    final["source_robustness_configuration_sha256"]=sha(path/"configuration.json")
    final["validation_robustness_prediction_sha256"]=source
    final["validation_robustness_verified"]=True
    val=dict(images=977,conditions=12,image_condition_evaluations=11724,
        binary_mismatches=0,thresholded_class_mismatches=0,clean_false_negatives=int(df.iloc[0].fn),
        clean_false_positives=int(df.iloc[0].fp),mean_perturbed_sensitivity=float(pert.sensitivity.mean()),
        worst_perturbed_sensitivity=float(pert.sensitivity.min()),
        mean_perturbed_specificity=float(pert.specificity.mean()),
        worst_perturbed_false_negatives=int(pert.fn.max()),unique_tumor_images_ever_missed=len(ever),
        false_negative_events_all_conditions=int(df.fn.sum()),mean_perturbed_binary_brier=float(pert.binary_brier.mean()))
    final["validation_robustness_result"]=val
    OUTPUT.mkdir(parents=True,exist_ok=True)
    names=["final_inference_configuration.json","final_robustness_metrics.csv","lock_verification.json"]
    check(not any((OUTPUT/n).exists() for n in names),"Final lock already exists; do not overwrite")
    df.to_csv(OUTPUT/names[1],index=False,mode="x")
    newjson(OUTPUT/names[2],dict(status="PASSED",**val,raw_threshold=.5,
        calibrated_threshold=final["calibrated_tumor_threshold"],test_partition_accessed=False))
    final["lock_verification_sha256"]=sha(OUTPUT/names[2])
    final["final_robustness_metrics_sha256"]=sha(OUTPUT/names[1])
    newjson(OUTPUT/names[0],final)
    print("\nFINAL CONFIGURATION LOCK: PASSED")
    print("Raw threshold:",final["raw_tumor_threshold"])
    print("Calibrated threshold:",format(final["calibrated_tumor_threshold"],".16f"))
    print("Image-condition evaluations:",11724)
    print("Binary/class mismatches: 0 / 0")
    print("Worst perturbed sensitivity:",f"{pert.sensitivity.min()*100:.4f}%")
    print("Worst perturbed FN:",pert.fn.max())
    print("Unique tumor images ever missed:",len(ever))
    print("Locked configuration:",OUTPUT/names[0])
    print("Locked configuration SHA256:",sha(OUTPUT/names[0]))
    print("Testing partition not accessed. No images, inference, fitting or training.")

if __name__=="__main__": main()
