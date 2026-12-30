"""BrainVita Phase 33 — read-only, validation-only Grad-CAM audit.

Save beside evaluate_locked_test.py and preprocessing.py in ~/brainvita.
  python -u explain_locked_model.py --smoke-test
  python -u explain_locked_model.py

The heatmaps describe positive spatial attribution to pre-calibration CNN
scores, not anatomical segmentation or validated tumor localization.
No test image access, training, fitting, threshold selection or model edits.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from datetime import datetime

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/explainability_final/E1_Resolution"
DATASET = ROOT / "reconstructed_dataset"
C = ["glioma", "meningioma", "notumor", "pituitary"]
TUMOR = np.array([0, 1, 3])
NO = 2
SEED = 42
REF_SHA = "5222aefba5924b1ac2de31d8cf165c220ddb0efbac64632ceca2fa752c5c4706"
# Match the established inference protocol tightly; allow a separately declared
# 1e-4 numerical tolerance for the graph used to compute gradients.
REPLAY_ATOL = 1e-6
GRAD_GRAPH_ATOL = 1e-4


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    check(spec is not None and spec.loader is not None, f"Cannot import {path}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def normalize(p):
    p = np.asarray(p, dtype=np.float64)
    check(p.ndim == 2 and p.shape[1] == 4 and np.isfinite(p).all()
          and (p >= 0).all() and (p <= 1).all()
          and np.allclose(p.sum(1), 1, atol=1e-6, rtol=0), "Invalid probabilities")
    return p / p.sum(1, keepdims=True)


def select_cases(d, cal, cfg, smoke=False):
    """Fixed seed; representative examples and deliberately selected errors."""
    d = d.sort_values("path").reset_index(drop=True).copy()
    probs = d[["raw_prob_" + c for c in C]].to_numpy()
    res = cal(probs, cfg)
    d["locked_class"] = res["predicted_class"]
    d["locked_binary"] = res["binary_prediction"]
    d["locked_tumor_score"] = res["tumor_probability"]
    tumor = d.true_class != "notumor"
    fn = tumor & ~d.locked_binary
    fp = ~tumor & d.locked_binary
    correct = d.true_class == d.locked_class
    subtype_error = tumor & d.locked_binary & ~correct
    check(int(fn.sum()) == 5 and int(fp.sum()) == 18, "Locked validation error counts changed")
    rng = np.random.default_rng(SEED)
    selections = []
    used = set()

    def take(mask, n, category, all_rows=False):
        pool = d.loc[mask].copy()
        if not all_rows:
            pool = pool.iloc[rng.permutation(len(pool))]
        count = 0
        for row in pool.to_dict("records"):
            if not all_rows and row["group_id"] in used:
                continue
            row["category"] = category
            selections.append(row)
            used.add(row["group_id"])
            count += 1
            if not all_rows and count == n:
                break
        check(all_rows or count == n, f"Insufficient independent candidate groups: {category}")

    # Reserve all misses before picking other examples, so that the same
    # candidate group does not also appear among sampled controls.
    take(fn, 1 if smoke else 5, "false_negative", all_rows=not smoke)
    for c in C:
        take(correct & (d.true_class == c), 1 if smoke else 3, "correct_" + c)
    if not smoke:
        take(fp, 5, "false_positive")
        take(subtype_error, 4, "subtype_error")

    result = pd.DataFrame(selections)
    check(result.path.is_unique and len(result) == (5 if smoke else 26), "Case selection failed")
    return result


def load_reference(final, cfg, helper, smoke):
    ref = helper.parent / "calibration_predictions.csv"
    check(sha(ref) == REF_SHA, "Archived calibration prediction checksum mismatch")
    d = pd.read_csv(ref, dtype={"group_id": str})
    check(len(d) == d.path.nunique() == 977 and d.group_id.nunique() == 863,
          "Unexpected validation reference")
    check(d.true_class.value_counts().to_dict() ==
          {"glioma":253, "meningioma":213, "notumor":249, "pituitary":262},
          "Unexpected class distribution")
    m = pd.read_csv(final.MANIFEST, dtype={"group_id":str, "sha256":str})
    m = m[m.new_split == "Validation"].copy()
    check(len(m) == 977 and m.group_id.nunique() == 863, "Validation manifest changed")
    m["path"] = [final.relative_dataset_path(p, "Validation", c)
                 for p, c in zip(m.destination_path, m["class"])]
    check(m.path.is_unique, "Duplicate validation paths")
    a = d.merge(m[["path","group_id","class","sha256"]], on="path", how="outer",
                validate="one_to_one", suffixes=("", "_manifest"), indicator=True)
    check(len(a) == 977 and (a["_merge"] == "both").all() and
          (a.group_id == a.group_id_manifest).all() and (a.true_class == a["class"]).all(),
          "Reference/manifest mismatch")
    cal = read_module("locked_calibration", helper).calibrated_prediction
    return select_cases(a, cal, cfg, smoke), cal


def prepare_cases(d, cv2, preprocessing):
    x = []
    dims = []
    for r in d.to_dict("records"):
        p = (DATASET / r["path"]).resolve()
        check(p.is_relative_to((DATASET / "Validation").resolve()) and p.is_file(),
              "Non-validation or missing path")
        check(sha(p) == r["sha256"], f"Image checksum changed: {r['path']}")
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        check(im is not None and im.ndim == 2, f"Unreadable image: {p}")
        z = preprocessing.prepare_model_input(im, "P2_Normalization")
        check(z.shape == (224,224,3) and z.dtype == np.float32 and
              np.isfinite(z).all() and z.min() >= 0 and z.max() <= 255, "Invalid input")
        x.append(z)
        dims.append(im.shape)
    return np.stack(x), dims


def gradcam_graph(tf, model):
    """Reuse original layer objects/weights, avoiding unsupported silent graph edits."""
    layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
    candidates = []
    for i,l in enumerate(layers):
        if isinstance(l, tf.keras.Model):
            try:
                target = l.get_layer("top_activation")
                candidates.append((i,l,target))
            except ValueError:
                pass
    check(len(candidates) == 1, "Expected exactly one nested EfficientNet with top_activation")
    i, backbone, target = candidates[0]
    check(i == 0, "Unexpected layers before EfficientNet; inspect graph before proceeding")
    check(len(target.output.shape) == 4, "Grad-CAM needs spatial features")
    # Recreate backbone forward with original internal graph and original weights.
    # top_activation is the final spatial activation (normally 7 x 7 x 1280).
    tap = tf.keras.Model(backbone.inputs, [target.output, backbone.output])
    tail = layers[i+1:]
    check(tail and isinstance(tail[-1], tf.keras.layers.Dense) and tail[-1].units == 4,
          "Expected four-unit Dense classification head")
    dense = tail[-1]
    check(tf.keras.activations.serialize(dense.activation) == "softmax",
          "Expected softmax activation on final Dense layer")
    allowed = (tf.keras.layers.GlobalAveragePooling2D, tf.keras.layers.GlobalMaxPooling2D,
               tf.keras.layers.Flatten, tf.keras.layers.Dropout,
               tf.keras.layers.Dense, tf.keras.layers.BatchNormalization,
               tf.keras.layers.Activation, tf.keras.layers.ReLU,
               tf.keras.layers.LayerNormalization)
    check(all(isinstance(l, allowed) for l in tail[:-1]),
          "Unexpected head architecture; inspect before proceeding")
    print("Backbone:", backbone.name, "Target activation:", target.name,
          "Shape:", tuple(target.output.shape), flush=True)
    print("Head:", " -> ".join(l.name for l in tail), flush=True)

    @tf.function(input_signature=[tf.TensorSpec((1,224,224,3), tf.float32)],
                 jit_compile=False)
    def explain(x):
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x)
            feat, y = tap(x, training=False)
            for l in tail[:-1]:
                # Layers with inference-dependent behavior explicitly receive training=False.
                if isinstance(l, (tf.keras.layers.Dropout, tf.keras.layers.BatchNormalization)):
                    y = l(y, training=False)
                else:
                    y = l(y)
            # Recover the original pre-softmax activations without mutating Dense.
            logits = tf.linalg.matmul(y, dense.kernel)
            if dense.use_bias:
                logits = tf.nn.bias_add(logits, dense.bias)
            probs = dense(y)
            tumor_logits = tf.gather(logits, [0,1,3], axis=1)
            tumor_support = tf.reduce_logsumexp(tumor_logits, axis=1) - logits[:,NO]
            no_support = -tumor_support
            # Conditional subtype evidence, one-versus-other-tumor-types;
            # independent of the binary tumor-versus-no-tumor target.
            scores = [tumor_support, no_support]
            for k in [0,1,3]:
                others = [j for j in [0,1,3] if j != k]
                scores.append(logits[:,k]-tf.reduce_logsumexp(tf.gather(logits,others,axis=1),axis=1))
        maps = []
        for s in scores:
            grad = tape.gradient(s, feat)
            if grad is None:
                raise RuntimeError("Grad-CAM activation is disconnected from a score")
            w = tf.reduce_mean(grad, axis=(1,2), keepdims=True)
            maps.append(tf.reduce_sum(w*feat,axis=-1)[0])
        del tape
        return probs, tf.nn.softmax(logits), tf.stack(maps), tf.stack(scores)

    return explain, backbone.name, target.name


def heatmap(raw, cv2):
    raw = np.asarray(raw, dtype=np.float32)
    check(raw.ndim == 2 and np.isfinite(raw).all(), "Non-finite Grad-CAM map")
    positive = np.maximum(raw, 0)
    peak = float(positive.max())
    if peak <= 0:
        return np.zeros((224,224),np.float32), peak, False
    resized = cv2.resize(positive/peak, (224,224), interpolation=cv2.INTER_LINEAR)
    return np.clip(resized,0,1), peak, True


def overlay(ax, img, hm, valid, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if valid:
        # Fixed colormap, alpha proportional to normalized attribution intensity.
        ax.imshow(hm, cmap="inferno", vmin=0,vmax=1, alpha=hm*.75)
    ax.set_title(title + ("" if valid else "\nNo positive attribution"), fontsize=10)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    final = read_module("heldout_utils", ROOT / "evaluate_locked_test.py")
    cfg, model_path, prep_path, helper = final.load_lock()
    d, cal = load_reference(final, cfg, helper, args.smoke_test)
    import cv2
    import tensorflow as tf
    import preprocessing
    check(sha(Path(preprocessing.__file__)) == cfg["preprocessing_sha256"],
          "Wrong preprocessing import")
    check(tf.__version__ == cfg["tensorflow"] and cv2.__version__ == cfg["opencv"],
          "Inference software versions changed")
    gpus = tf.config.list_physical_devices("GPU")
    check(gpus, "GPU not detected; use verified inference environment")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g,True)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    check(tf.keras.mixed_precision.global_policy().name == "float32", "Float32 required")

    print("="*65)
    print("BRAINVITA — LOCKED MODEL EXPLAINABILITY")
    print("Scope: Validation only | Smoke test:", args.smoke_test)
    print("Selected cases:",len(d))
    print(d.category.value_counts().to_string())
    x,dims = prepare_cases(d,cv2,preprocessing)
    model = tf.keras.models.load_model(model_path, compile=False)
    model.jit_compile = False
    model.run_eagerly = False
    check(tuple(model.input_shape[1:]) == (224,224,3) and model.output_shape[-1] == 4
          and str(model.compute_dtype) == "float32", "Model shape or dtype mismatch")
    ds = tf.data.Dataset.from_tensor_slices(x).batch(1,drop_remainder=False).prefetch(tf.data.AUTOTUNE)
    raw = model.predict(ds,verbose=0)
    reference = normalize(d[["raw_prob_"+c for c in C]].to_numpy())
    replay_diff = np.max(np.abs(normalize(raw)-reference),axis=1)
    res = cal(raw,cfg)
    check(np.max(replay_diff) <= REPLAY_ATOL and
          np.array_equal(res["predicted_class"],d.locked_class.to_numpy()) and
          np.array_equal(res["binary_prediction"],d.locked_binary.to_numpy()),
          f"Locked inference replay failed; max probability difference={replay_diff.max():.8g}")
    print("Locked inference replay: PASSED; max difference",float(replay_diff.max()),flush=True)
    explain,backbone,target = gradcam_graph(tf,model)
    out = OUTPUT / ("smoke_test" if args.smoke_test else "full") / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    d[["path","true_class","group_id","category","locked_class","locked_binary",
       "locked_tumor_score","sha256"]].to_csv(out/"selected_cases.csv",index=False)
    diagnostics = []
    maps_by_case = []
    # First verify every selected case. Do not emit heatmaps if any graph
    # probability or locked decision fails to reproduce.
    for i,img in enumerate(x):
        p,logit_p,maps,scores = explain(tf.convert_to_tensor(img[None,...]))
        p = np.asarray(p)
        logit_p = np.asarray(logit_p)
        maps = np.asarray(maps)
        scores = np.asarray(scores)
        reconstructed = cal(p,cfg)
        diff = float(np.max(np.abs(normalize(p)-normalize(raw[i:i+1]))))
        logits_diff = float(np.max(np.abs(p-logit_p)))
        matches = bool(reconstructed["predicted_class"][0] == res["predicted_class"][i]
                       and reconstructed["binary_prediction"][0] == res["binary_prediction"][i])
        ok = bool(diff <= GRAD_GRAPH_ATOL and logits_diff <= REPLAY_ATOL and matches
                  and np.isfinite(maps).all() and np.isfinite(scores).all())
        diagnostics.append(dict(path=d.iloc[i].path,reference_difference=float(replay_diff[i]),
             gradient_graph_difference=diff,softmax_reconstruction_difference=logits_diff,
             decision_matches=matches,passed=ok))
        maps_by_case.append(maps)
        print(f"{i+1:02d}/{len(d)} | {d.iloc[i].category:22s} | graph diff={diff:.3g} | {'PASS' if ok else 'FAIL'}",flush=True)
    pd.DataFrame(diagnostics).to_csv(out/"graph_verification.csv",index=False)
    check(all(r["passed"] for r in diagnostics),
          f"Grad-CAM graph verification failed; inspect {out/'graph_verification.csv'}")

    rows = []
    for i,(img,rawmaps,dim) in enumerate(zip(x,maps_by_case,dims)):
        r = d.iloc[i]
        pred = str(res["predicted_class"][i])
        tumor_hm,tumor_peak,tumor_ok = heatmap(rawmaps[0],cv2)
        no_hm,no_peak,no_ok = heatmap(rawmaps[1],cv2)
        sub_ok = False;sub_peak = None;sub_hm = np.zeros((224,224),np.float32)
        if pred != "notumor":
            sub_hm,sub_peak,sub_ok = heatmap(rawmaps[2+list(TUMOR).index(C.index(pred))],cv2)
        f = f"{i+1:02d}_{r.category}"
        fig,ax = plt.subplots(1,4,figsize=(13,4),layout="constrained")
        gray = img[:,:,0]
        ax[0].imshow(gray,cmap="gray",vmin=0,vmax=255)
        ax[0].set_title("P2 model input\n224 × 224",fontsize=10);ax[0].axis("off")
        overlay(ax[1],gray,tumor_hm,tumor_ok,"Supports tumor score")
        overlay(ax[2],gray,no_hm,no_ok,"Supports no-tumor score")
        if pred != "notumor":
            overlay(ax[3],gray,sub_hm,sub_ok,f"Supports subtype: {pred}")
        else:
            ax[3].text(.5,.5,"Subtype not assigned\nby locked decision",ha="center",va="center",fontsize=11)
            ax[3].axis("off")
        fig.suptitle(f"Validation · {r.category} | Label: {r.true_class} | Locked prediction: {pred}\n"
                     f"Calibrated tumor score: {float(res['tumor_probability'][i]):.4f} "
                     f"| Source: {dim[1]} × {dim[0]} | {Path(r.path).name}",fontsize=12)
        fig.text(.5,.01,"Positive Grad-CAM attribution, independently normalized; not a tumor boundary.",ha="center",fontsize=9)
        fig.savefig(out/(f+".png"),dpi=180,bbox_inches="tight",pad_inches=.2)
        plt.close(fig)
        np.savez_compressed(out/(f+"_maps.npz"),raw_signed_maps=rawmaps,
                            tumor=tumor_hm,notumor=no_hm,subtype=sub_hm)
        rows.append(dict(path=r.path,category=r.category,group_id=r.group_id,true_class=r.true_class,
             predicted_class=pred,tumor_probability=float(res["tumor_probability"][i]),
             source_width=int(dim[1]),source_height=int(dim[0]),tumor_positive_peak=tumor_peak,
             notumor_positive_peak=no_peak,subtype_positive_peak=sub_peak,
             tumor_map_nonzero=tumor_ok,notumor_map_nonzero=no_ok,
             subtype_map_applicable=pred!="notumor",subtype_map_nonzero=sub_ok,
             panel=f+".png",arrays=f+"_maps.npz"))
    pd.DataFrame(rows).to_csv(out/"explanation_index.csv",index=False)
    # Verify the frozen artifact lock again, including model/helper/preprocessing.
    final.load_lock()
    summary = dict(status="PASSED",scope="Validation",smoke_test=args.smoke_test,images=len(d),
        selected_categories={str(k):int(v) for k,v in d.category.value_counts().items()},
        configuration_sha256=final.LOCK_SHA,model_sha256=cfg["model_sha256"],
        backbone=backbone,activation=target,replay_atol=REPLAY_ATOL,gradient_graph_atol=GRAD_GRAPH_ATOL,
        max_replay_difference=float(replay_diff.max()),
        max_grad_graph_difference=max(r["gradient_graph_difference"] for r in diagnostics),
        graph_decision_mismatches=sum(not r["decision_matches"] for r in diagnostics),
        tumor_maps_nonzero=sum(r["tumor_map_nonzero"] for r in rows),
        notumor_maps_nonzero=sum(r["notumor_map_nonzero"] for r in rows),
        subtype_maps_applicable=sum(r["subtype_map_applicable"] for r in rows),
        subtype_maps_nonzero=sum(r["subtype_map_nonzero"] for r in rows),
        target_scores=["tumor logsumexp minus notumor logit","negative of tumor score",
                       "selected tumor logit minus logsumexp of other tumor logits"],
        note="Positive coarse Grad-CAM attribution, not segmentation, clinical evidence, or validated localization. Selected validation cases are descriptive, not a performance estimate.")
    final.write_json(out/"summary.json",summary)
    print("="*65)
    print("EXPLAINABILITY AUDIT: PASSED")
    print(json.dumps(summary,indent=2))
    print("Reports saved to:",out)
    print("Testing partition not accessed. No fitting, training or model changes.")
    print("="*65)


if __name__ == "__main__":
    main()
