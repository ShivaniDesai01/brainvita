"""BrainVita Phase 31.5: validation-only calibrated robustness verification.

Save at the BrainVita project root, beside preprocessing.py.
Requires the unmodified Phase 31.4 files extracted into
results/deployment_calibration/E1_Resolution/.

Run:
    python -u verify_calibrated_robustness.py --smoke-test
    python -u verify_calibrated_robustness.py

No fitting or threshold optimization. Same twelve perturbations and same
validation manifest order as the corrective robustness audit. Batch size 1
throughout; compare original raw 0.5 and fixed calibrated threshold on the
same predictions. No testing partition access or existing-file modifications.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path
from datetime import datetime

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CAL = ROOT / "results/deployment_calibration/E1_Resolution"
MODEL = ROOT / "results/corrective_cnn/E1_Resolution/best_model.keras"
VALIDATION = ROOT / "reconstructed_dataset/Validation"
OUTPUT = ROOT / "results/calibrated_robustness/E1_Resolution"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
TUMOR = np.array([0, 1, 3])
NOTUMOR = 2
SEED = 42
IMAGE_SIZE = 224
REPLAY_ATOL = 1e-6
EXPECTED_COUNTS = {"glioma":253,"meningioma":213,"notumor":249,"pituitary":262}
EXPECTED_ACQUISITION = {"A_Neither":776,"B_Low_resolution_only":92,
                        "C_Extreme_intensity_only":41,"D_Both":68}
EXPECTED_FILES = {
    "calibration_configuration.json":"5294e8b138d3b73a48f301d6f975e334ea24c4fb207fb8a3a14f5b4da2633bf8",
    "calibration_inference.py":"2fcad96f35f94237e90a6e2263501959386d6f93239154a2d9f6f20ba62ae851",
    "calibration_predictions.csv":"5222aefba5924b1ac2de31d8cf165c220ddb0efbac64632ceca2fa752c5c4706",
}
# Historical full input hashes: same source pixels, perturbations, order,
# preprocessing and float32 tensor layout as the original corrective audit.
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
CONDITIONS = list(EXPECTED_INPUTS)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# Perturbations copied verbatim from the previously verified audit.
def adjust_brightness(image, factor):

    result = image.astype(np.float32) * factor

    return np.clip(
        result, 0, 255
    ).astype(np.uint8)


def adjust_contrast(image, factor):

    mask = image > 0

    if not mask.any():
        return image.copy()

    mean = image[mask].mean()

    result = (
        image.astype(np.float32) - mean
    ) * factor + mean

    result = np.clip(
        result, 0, 255
    ).astype(np.uint8)

    result[~mask] = 0

    return result


def add_noise(image, rng, sigma=5):

    noise = rng.normal(
        0, sigma, image.shape
    )

    result = (
        image.astype(np.float32) + noise
    )

    result = np.clip(
        result, 0, 255
    ).astype(np.uint8)

    result[image == 0] = 0

    return result


def reduce_resolution(image):

    h, w = image.shape

    reduced = cv2.resize(
        image,
        (max(1, w // 2), max(1, h // 2)),
        interpolation=cv2.INTER_AREA
    )

    return cv2.resize(
        reduced,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )


def jpeg_compression(image):

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 40]
    )

    if not success:
        raise RuntimeError(
            "JPEG encoding failed"
        )

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_GRAYSCALE
    )

    if decoded is None:
        raise RuntimeError(
            "JPEG decoding failed"
        )

    return decoded


def mask_border(image):

    result = image.copy()

    h, w = image.shape

    bh = max(1, round(h * 0.05))
    bw = max(1, round(w * 0.05))

    result[:bh, :] = 0
    result[-bh:, :] = 0
    result[:, :bw] = 0
    result[:, -bw:] = 0

    return result


def perturb(image, condition, index):

    rng = np.random.default_rng(
        SEED + index
    )

    if condition == "R0_Baseline":
        return image.copy()

    if condition == "R1_Mild_Blur":
        return cv2.GaussianBlur(
            image, (3, 3), 0.6
        )

    if condition == "R2_Moderate_Blur":
        return cv2.GaussianBlur(
            image, (5, 5), 1.2
        )

    if condition == "R3_Low_Brightness":
        return adjust_brightness(
            image, 0.8
        )

    if condition == "R4_High_Brightness":
        return adjust_brightness(
            image, 1.2
        )

    if condition == "R5_Low_Contrast":
        return adjust_contrast(
            image, 0.8
        )

    if condition == "R6_High_Contrast":
        return adjust_contrast(
            image, 1.2
        )

    if condition == "R7_Gaussian_Noise":
        return add_noise(
            image, rng, sigma=5
        )

    if condition == "R8_Low_Resolution":
        return reduce_resolution(image)

    if condition == "R9_JPEG_Compression":
        return jpeg_compression(image)

    if condition == "R10_Border_Masking":
        return mask_border(image)

    if condition == "R11_Combined":

        result = cv2.GaussianBlur(
            image, (3, 3), 0.6
        )

        result = adjust_brightness(
            result, 0.9
        )

        result = add_noise(
            result, rng, sigma=3
        )

        return result

    raise ValueError(condition)



def load_config():
    for name, digest in EXPECTED_FILES.items():
        path = CAL/name
        check(path.is_file(), f"Missing {path}; extract the original calibration audit ZIP")
        check(sha(path) == digest, f"Changed calibration artifact: {path}; restore original ZIP file")
    conf = json.loads((CAL/"calibration_configuration.json").read_text())
    check(conf["class_order"] == CLASSES and conf["batch_size"] == 1 and
          conf["preprocessing"] == "P2_Normalization" and conf["seed"] == SEED and
          conf["op_determinism"] and not conf["jit_compile"] and
          conf["compute_dtype"] == "float32", "Calibration inference protocol differs")
    check(conf["selected_model"] == str(MODEL.relative_to(ROOT)), "Wrong model path")
    check(sha(MODEL) == conf["model_sha256"], "Model checksum mismatch")
    check(conf["calibration"] == "Hierarchical_Platt", "Wrong calibration")
    # Load exactly the verified, previously delivered inference helper; never refit.
    spec = importlib.util.spec_from_file_location("locked_calibration", CAL/"calibration_inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return conf, module.calibrated_prediction


def load_manifest(smoke):
    d = pd.read_csv(CAL/"calibration_predictions.csv", dtype={"group_id":str})
    check(len(d) == d.path.nunique() == 977 and d.group_id.nunique() == 863,
          "Unexpected validation manifest")
    check(not d[["path","true_class","group_id"]].isna().any().any(), "Missing manifest value")
    check(d.true_class.value_counts().to_dict() == EXPECTED_COUNTS, "Class counts differ")
    check(d.groupby("group_id").true_class.nunique().max() == 1, "Inconsistent group labels")
    hist_path = MODEL.parent/"validation_predictions.csv"
    hist = pd.read_csv(hist_path)
    check(d[["path","true_class"]].equals(hist[["path","true_class"]]),
          "Validation path order differs from original training manifest")
    meta = pd.read_csv(ROOT/"results/corrective_audit/combined_matched.csv").set_index("path")
    check(meta.index.is_unique and set(meta.index) == set(d.path), "Acquisition metadata mismatch")
    meta = meta.loc[d.path]
    check(np.array_equal(meta["class"],d.true_class), "Acquisition class mismatch")
    d["acquisition_group"] = meta.acquisition_group.to_numpy()
    check(d.acquisition_group.value_counts().to_dict() == EXPECTED_ACQUISITION, "Acquisition counts differ")
    d["original_index"] = np.arange(len(d))
    if smoke:
        # Batch-1 inference allows a true subset; original_index still controls perturbation RNG.
        sample = set(d.groupby("true_class",sort=False).head(5).index)
        s = d.raw_tumor_probability.to_numpy()
        t = d.true_class != "notumor"
        sample.update(np.flatnonzero(t & (s < .5)))
        sample.update(np.argsort(np.abs(s-.5),kind="stable")[:4])
        sample.update(np.argsort(np.abs(s-.6695659309726117),kind="stable")[:4])
        d = d.iloc[sorted(sample)].reset_index(drop=True)
    paths = []
    val = VALIDATION.resolve()
    check(val == VALIDATION.absolute(), "Validation root redirected")
    for relative, label in zip(d.path,d.true_class):
        path = Path(relative)
        check(not path.is_absolute() and len(path.parts)==3 and
              path.parts[:2]==("Validation", label) and ".." not in path.parts,
              f"Invalid validation path: {relative}")
        resolved = (VALIDATION.parent/path).resolve()
        check(resolved.is_relative_to(val) and resolved.is_file(),
              f"Invalid or missing validation image: {relative}")
        paths.append(resolved)
    return d, paths


def predict_condition(model, d, paths, condition, tf, preprocessing, smoke):
    images = np.empty((len(d),IMAGE_SIZE,IMAGE_SIZE,3),dtype=np.float32)
    for i,(path,original_index) in enumerate(zip(paths,d.original_index)):
        im = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        check(im is not None, f"Unreadable image: {path}")
        modified = perturb(im,condition,int(original_index))
        prepared = preprocessing.prepare_model_input(modified,"P2_Normalization")
        check(prepared.shape == (IMAGE_SIZE,IMAGE_SIZE,3) and prepared.dtype == np.float32
              and np.isfinite(prepared).all() and prepared.min()>=0 and prepared.max()<=255,
              f"Invalid model input: {path}")
        images[i] = prepared
    digest = hashlib.sha256(memoryview(images).cast("B")).hexdigest()
    print(condition, "input SHA256:", digest, flush=True)
    if not smoke:
        check(digest == EXPECTED_INPUTS[condition],
              f"Historical input hash mismatch for {condition}; stop and investigate")
    else:
        print("Smoke subset: full-input hash comparison not applicable.")
    ds = tf.data.Dataset.from_tensor_slices(images).batch(1,drop_remainder=False).prefetch(tf.data.AUTOTUNE)
    p = np.asarray(model.predict(ds,verbose=0))
    check(p.shape==(len(d),4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
          and np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-6), "Invalid model probabilities")
    return p,digest


def safe_mean(values):
    return float(np.mean(values)) if len(values) else np.nan


def evaluated(raw, result, y, conf):
    # Original threshold uses the raw softmax tumor probability, as in the prior audit.
    # Comparability check against normalized tumor mass used for calibration.
    raw = np.asarray(raw)
    norm = raw.astype(np.float64) / raw.astype(np.float64).sum(1,keepdims=True)
    t = y != NOTUMOR
    raw_b = (1-raw[:,NOTUMOR]) >= .5
    norm_b = result["raw_tumor_probability"] >= .5
    check(np.array_equal(raw_b,norm_b), "Raw and normalized 0.5 decisions differ; review rounding")
    candidate_b = np.asarray(result["binary_prediction"],dtype=bool)
    check(np.array_equal(candidate_b, result["raw_tumor_probability"]>=conf["raw_tumor_threshold"]),
          "Calibrated/raw candidate thresholds disagree")
    check(not (candidate_b&~raw_b).any(), "Unexpected positive under higher raw candidate threshold")
    original_class = np.where(raw_b,TUMOR[norm[:,TUMOR].argmax(1)],NOTUMOR)
    candidate_class = np.array([CLASSES.index(c) for c in result["predicted_class"]])
    cal_p = result["probabilities"]
    return {
        "Original_raw_0.5":dict(binary=raw_b,classification=original_class,
            argmax=raw.argmax(1),tumor_probability=norm[:,TUMOR].sum(1),probabilities=norm),
        "Calibrated_candidate":dict(binary=candidate_b,classification=candidate_class,
            argmax=cal_p.argmax(1),tumor_probability=result["tumor_probability"],probabilities=cal_p)
    }


def ece(prob, target):
    ids = np.minimum((np.clip(prob,0,1)*10).astype(int),9)
    return float(sum(np.sum(ids==i)/len(prob)*abs(np.mean(prob[ids==i])-np.mean(target[ids==i]))
                     for i in range(10) if (ids==i).any()))


def decision_metrics(y, item):
    b=item["binary"];cl=item["classification"];a=item["argmax"];t=y!=NOTUMOR
    sensitivity = safe_mean(b[t]);specificity = safe_mean(~b[~t])
    ba=lambda pr:float(np.mean([np.mean(pr[y==k]==k) for k in np.unique(y)]))
    return dict(images=len(y),tumors=int(t.sum()),notumor=int((~t).sum()),
        fn=int((t&~b).sum()),fp=int((~t&b).sum()),
        tp=int((t&b).sum()),tn=int((~t&~b).sum()),
        sensitivity=sensitivity,specificity=specificity,
        binary_balanced_accuracy=(sensitivity+specificity)/2,
        thresholded_multiclass_accuracy=float((cl==y).mean()),
        thresholded_multiclass_ba=ba(cl),
        argmax_multiclass_accuracy=float((a==y).mean()),argmax_multiclass_ba=ba(a))


def score_metrics(y,item):
    s=item["tumor_probability"];p=item["probabilities"];t=y!=NOTUMOR
    return dict(binary_brier=float(np.mean((s-t)**2)),binary_ece_10=ece(s,t),
                binary_log_loss=float(log_loss(t,s,labels=[False,True])),
                binary_roc_auc=float(roc_auc_score(t,s)) if len(np.unique(t))==2 else np.nan,
                multiclass_brier=float(np.mean(np.sum((p-np.eye(4)[y])**2,axis=1))),
                multiclass_log_loss=float(log_loss(y,p,labels=np.arange(4))))


def subset(item, m):
    return {k:v[m] for k,v in item.items()}


def transition(y, ref_b, cand_b):
    t=y!=NOTUMOR
    return dict(new_fn=int((t&ref_b&~cand_b).sum()),recovered_fn=int((t&~ref_b&cand_b).sum()),
                new_fp=int((~t&~ref_b&cand_b).sum()),recovered_fp=int((~t&ref_b&~cand_b).sum()),
                binary_flip_rate=float((ref_b!=cand_b).mean()))


def baseline_verify(d, result, policies, y, out):
    norm = policies["Original_raw_0.5"]["probabilities"]
    ref_raw = d[["raw_prob_"+c for c in CLASSES]].to_numpy()
    ref_cal = d[["final_fit_calibrated_prob_"+c for c in CLASSES]].to_numpy()
    diff_raw=np.max(np.abs(norm-ref_raw),axis=1)
    diff_cal=np.max(np.abs(result["probabilities"]-ref_cal),axis=1)
    raw_ref_binary=d.raw_tumor_probability.to_numpy()>=.5
    raw_diff=policies["Original_raw_0.5"]["binary"]!=raw_ref_binary
    raw_class_diff=norm.argmax(1)!=ref_raw.argmax(1)
    bdiff=result["binary_prediction"]!=d.final_fit_binary_prediction.to_numpy(dtype=bool)
    cdiff=result["predicted_class"]!=d.final_fit_thresholded_class.to_numpy()
    passed=bool(diff_raw.max()<=REPLAY_ATOL and diff_cal.max()<=REPLAY_ATOL and
                not raw_diff.any() and not raw_class_diff.any() and not bdiff.any() and not cdiff.any())
    summary=dict(images=len(d),raw_max_abs_difference=float(diff_raw.max()),
        calibrated_max_abs_difference=float(diff_cal.max()),original_binary_mismatches=int(raw_diff.sum()),
        original_multiclass_mismatches=int(raw_class_diff.sum()),
        calibrated_binary_mismatches=int(bdiff.sum()),calibrated_class_mismatches=int(cdiff.sum()),
        absolute_tolerance=REPLAY_ATOL,pass_=passed)
    diag=d[["path","true_class"]].copy()
    diag["raw_max_abs_difference"]=diff_raw;diag["calibrated_max_abs_difference"]=diff_cal
    diag["original_binary_mismatch"]=raw_diff;diag["original_multiclass_mismatch"]=raw_class_diff
    diag["calibrated_binary_mismatch"]=bdiff;diag["calibrated_class_mismatch"]=cdiff
    diag.to_csv(out/"baseline_diagnostics.csv",index=False)
    write_json(out/"baseline_verification.json",summary)
    print("BASELINE VERIFICATION:", "PASSED" if passed else "FAILED", summary, flush=True)
    check(passed,"Clean batch-1/calibration replay failed; investigate before proceeding")


def plot_metrics(df,out):
    order=df.condition.drop_duplicates().tolist()
    fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    for ax,key,title in zip(axs,["sensitivity","specificity","fn"],
                            ["Sensitivity (%)","Specificity (%)","False negatives"]):
        for name,color in [("Original_raw_0.5","#637083"),("Calibrated_candidate","#6b3cc9")]:
            z=df[df.policy==name].set_index("condition").loc[order]
            ax.plot(np.arange(len(order)),z[key]*(100 if key!="fn" else 1),
                    marker="o",color=color,label=name.replace("_"," "))
        ax.set_xticks(np.arange(len(order)),[x.split("_")[0] for x in order])
        ax.set_title(title);ax.set_xlabel("Condition");ax.grid(alpha=.18)
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle("BrainVita — fixed E1 batch-1 operating points",fontweight="bold")
    fig.savefig(out/"operating_point_robustness.png",dpi=180);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-test",action="store_true")
    args=ap.parse_args()
    global cv2
    import cv2
    import tensorflow as tf
    import preprocessing

    conf, calibrate = load_config()
    check(sha(Path(preprocessing.__file__))==conf["preprocessing_sha256"],"Preprocessing checksum mismatch")
    check(list(preprocessing.CLASSES)==CLASSES and preprocessing.IMAGE_SIZE==IMAGE_SIZE,
          "Preprocessing class order or image size mismatch")
    check(tf.__version__==conf["tensorflow"] and cv2.__version__==conf["opencv"],
          "Inference software versions differ from original verification")
    gpus=tf.config.list_physical_devices("GPU")
    check(bool(gpus),"GPU not detected; use original training environment")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu,True)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    check(str(tf.keras.mixed_precision.global_policy().name)=="float32","Float32 policy required")
    d,paths=load_manifest(args.smoke_test)
    y=d.true_class.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    t=y!=NOTUMOR
    conditions = (["R0_Baseline","R2_Moderate_Blur","R7_Gaussian_Noise","R11_Combined"]
                  if args.smoke_test else CONDITIONS)
    out=OUTPUT/("smoke_test" if args.smoke_test else "full")/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("="*65)
    print("BRAINVITA - CALIBRATED ROBUSTNESS VERIFICATION")
    print("Model: E1_Resolution; fixed calibration; batch size: 1")
    print("Smoke test:",args.smoke_test,"Images:",len(d),"Conditions:",len(conditions))
    print("Original raw threshold: 0.5")
    print("Candidate calibrated threshold:",conf["calibrated_tumor_threshold"])
    print("Candidate equivalent raw threshold:",conf["raw_tumor_threshold"])
    print("Report directory:",out)
    write_json(out/"configuration.json",dict(scope="Validation",smoke_test=args.smoke_test,
        images=len(d),conditions=conditions,calibration=conf,
        calibration_artifact_sha256=EXPECTED_FILES,seed=SEED,batch_size=1,
        expected_full_input_hashes=EXPECTED_INPUTS,baseline_tolerance=REPLAY_ATOL,
        review_rule="Any additional FN at candidate versus original on identical clean/perturbed inputs triggers review; not a clinical requirement.",
        tensorflow=tf.__version__,opencv=cv2.__version__,numpy=np.__version__,
        gpu=[str(tf.config.experimental.get_device_details(gpu)) for gpu in gpus]))
    model=tf.keras.models.load_model(MODEL,compile=False)
    model.jit_compile=False;model.run_eagerly=False
    check(tuple(model.input_shape[1:])==(224,224,3) and model.output_shape[-1]==4
          and str(model.compute_dtype)=="float32","Model shape or precision changed")
    rows=[];comparisons=[];subrows=[];hashes={};predictions=[];baseline=None
    for condition in conditions:
        start=time.perf_counter()
        raw,digest=predict_condition(model,d,paths,condition,tf,preprocessing,args.smoke_test)
        hashes[condition]=digest
        result=calibrate(raw,conf)
        policies=evaluated(raw,result,y,conf)
        if condition=="R0_Baseline":
            baseline_verify(d,result,policies,y,out)
            baseline=policies
        original=policies["Original_raw_0.5"]
        candidate=policies["Calibrated_candidate"]
        delta=transition(y,original["binary"],candidate["binary"])
        comparisons.append(dict(condition=condition,**delta))
        for name,item in policies.items():
            row=dict(condition=condition,policy=name,**decision_metrics(y,item),**score_metrics(y,item))
            own=transition(y,baseline[name]["binary"],item["binary"])
            row.update({"versus_clean_"+k:v for k,v in own.items()})
            row["thresholded_multiclass_flip_rate_vs_clean"]=float((item["classification"]!=baseline[name]["classification"]).mean())
            row["seconds"]=time.perf_counter()-start
            rows.append(row)
            for group in sorted(set(d.acquisition_group)):
                mask=d.acquisition_group.to_numpy()==group
                gmet=decision_metrics(y[mask],subset(item,mask))
                own=transition(y[mask],baseline[name]["binary"][mask],item["binary"][mask])
                subrows.append(dict(condition=condition,policy=name,group=group,**gmet,
                    **{"versus_clean_"+k:v for k,v in own.items()}))
        data=d[["path","true_class","group_id","acquisition_group","original_index"]].copy()
        data.insert(0,"condition",condition)
        for j,c in enumerate(CLASSES):
            data["model_prob_"+c]=raw[:,j]
            data["calibrated_prob_"+c]=result["probabilities"][:,j]
        data["raw_tumor_probability"]=result["raw_tumor_probability"]
        data["calibrated_tumor_probability"]=result["tumor_probability"]
        data["original_binary_prediction"]=original["binary"].astype(int)
        data["calibrated_binary_prediction"]=candidate["binary"].astype(int)
        data["original_argmax_class"]=np.array(CLASSES)[original["argmax"]]
        data["original_thresholded_class"]=np.array(CLASSES)[original["classification"]]
        data["calibrated_thresholded_class"]=result["predicted_class"]
        data["additional_fn_candidate_vs_original"]=t&original["binary"]&~candidate["binary"]
        data["recovered_fp_candidate_vs_original"]=~t&original["binary"]&~candidate["binary"]
        data["new_fn_calibrated_vs_clean"]=t&baseline["Calibrated_candidate"]["binary"]&~candidate["binary"]
        data["new_fn_original_vs_clean"]=t&baseline["Original_raw_0.5"]["binary"]&~original["binary"]
        data.to_csv(out/f"{condition}_predictions.csv",index=False)
        predictions.append(data)
        a,b=rows[-2:]
        print(f"{condition:25s} original FN={a['fn']:2d} FP={a['fp']:2d} "
              f"candidate FN={b['fn']:2d} FP={b['fp']:2d} "
              f"new FN={delta['new_fn']:2d} recovered FP={delta['recovered_fp']:2d} "
              f"time={time.perf_counter()-start:.1f}s",flush=True)
        # Preserve progress after every completed condition, even on interruption.
        pd.DataFrame(rows).to_csv(out/"robustness_metrics.csv",index=False)
        pd.DataFrame(comparisons).to_csv(out/"paired_threshold_comparison.csv",index=False)
        pd.DataFrame(subrows).to_csv(out/"subgroup_metrics.csv",index=False)
        write_json(out/"input_hashes.json",hashes)
    detail=pd.concat(predictions,ignore_index=True)
    detail[detail.additional_fn_candidate_vs_original].to_csv(out/"additional_false_negatives.csv",index=False)
    detail[detail.recovered_fp_candidate_vs_original].to_csv(out/"recovered_false_positives.csv",index=False)
    fncounts=[]
    for name,col in [("Original_raw_0.5","original_binary_prediction"),("Calibrated_candidate","calibrated_binary_prediction")]:
        tumors=detail[detail.true_class!="notumor"]
        missed=tumors[tumors[col]==0].groupby("path").agg(miss_conditions=("condition","nunique")).reset_index()
        missed.insert(0,"policy",name);fncounts.append(missed)
    pd.concat(fncounts,ignore_index=True).to_csv(out/"ever_missed_images.csv",index=False)
    metrics=pd.DataFrame(rows); compare=pd.DataFrame(comparisons)
    sums=[]
    for name,z in metrics.groupby("policy",sort=False):
        pert=z[z.condition!="R0_Baseline"]
        missed_col="original_binary_prediction" if name=="Original_raw_0.5" else "calibrated_binary_prediction"
        fn=detail[(detail.true_class!="notumor")&(detail[missed_col]==0)]
        sums.append(dict(policy=name,clean_fn=int(z.iloc[0].fn),clean_fp=int(z.iloc[0].fp),
            mean_perturbed_sensitivity=float(pert.sensitivity.mean()),
            worst_perturbed_sensitivity=float(pert.sensitivity.min()),
            mean_perturbed_specificity=float(pert.specificity.mean()),
            worst_perturbed_specificity=float(pert.specificity.min()),
            mean_perturbed_binary_ba=float(pert.binary_balanced_accuracy.mean()),
            mean_perturbed_thresholded_multiclass_ba=float(pert.thresholded_multiclass_ba.mean()),
            worst_perturbed_fn=int(pert.fn.max()),worst_perturbed_fp=int(pert.fp.max()),
            mean_perturbed_brier=float(pert.binary_brier.mean()),
            mean_perturbed_binary_ece=float(pert.binary_ece_10.mean()),
            unique_tumor_images_ever_missed=int(fn.path.nunique()),
            fn_events_all_conditions=int(len(fn))))
    pd.DataFrame(sums).to_csv(out/"robustness_summary.csv",index=False)
    extra=detail[detail.additional_fn_candidate_vs_original]
    recovered=detail[detail.recovered_fp_candidate_vs_original]
    status="COMPLETE_REVIEW_REQUIRED" if len(extra) else "COMPLETE_NO_ADDITIONAL_MISSES"
    # No result here automatically promotes or modifies a deployment threshold.
    report=dict(scope="smoke_test" if args.smoke_test else "full_validation",
        status=status,conditions=len(conditions),validation_images=len(d),
        additional_fn_events_candidate_vs_original=int(len(extra)),
        unique_additional_fn_images=int(extra.path.nunique()),
        recovered_fp_events_candidate_vs_original=int(len(recovered)),
        unique_recovered_fp_images=int(recovered.path.nunique()),
        review_rule="Any candidate-only miss relative to original threshold triggers review. This criterion is exploratory, not clinical validation.",
        baseline_and_perturbation_summaries=sums,
        no_test_partition_access=True,no_model_training=True)
    write_json(out/"summary.json",report)
    plot_metrics(metrics,out)
    for name,digest in EXPECTED_FILES.items():
        check(sha(CAL/name)==digest,"Calibration artifact changed during verification")
    check(sha(MODEL)==conf["model_sha256"],"Model changed")
    check(sha(Path(preprocessing.__file__))==conf["preprocessing_sha256"],"Preprocessing changed")
    print("\nPAIRED THRESHOLD COMPARISON")
    print(compare[["condition","new_fn","recovered_fn","new_fp","recovered_fp"]].to_string(index=False))
    print("\nROBUSTNESS SUMMARY")
    print(pd.DataFrame(sums).round(6).to_string(index=False))
    print("\nStatus:",status)
    print("Additional FN events (candidate vs original):",len(extra))
    print("Unique additional FN images:",extra.path.nunique())
    print("Recovered FP events (candidate vs original):",len(recovered))
    print("Reports saved to:",out)
    print("Testing partition not accessed. No training, fitting or threshold changes.")
    print("="*65)


if __name__=="__main__":
    main()
