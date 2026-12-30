"""BrainVita Phase 34 — local research inference engine.

Save in ~/brainvita beside preprocessing.py, evaluate_locked_test.py,
and explain_locked_model.py. Reuses the verified frozen artifacts.

Commands:
  python -u brainvita_backend.py --input-tests
  python -u brainvita_backend.py --smoke-test
  python -u brainvita_backend.py --image /path/to/sample.jpg

Python integration:
  engine = BrainVitaEngine()
  result = engine.predict_bytes(image_bytes, include_explanation=True)

No server, network requests, uploads to third parties, training, or test-set
reads by the engine. Prediction data are returned in memory. Optional PNGs
are base64-encoded. This prototype cannot verify modality or clinical quality.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import importlib.util
import io
import json
import os
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
C = ("glioma", "meningioma", "notumor", "pituitary")
TUMOR = (0, 1, 3)
SEED = 42
LOCK_SHA = "57250a3c55b528f9364a8fbd4160da9510e50106d92c226f562abae14b5fa8c1"
UTILITY_SHAS = {
    "evaluate_locked_test.py":"098c13276160021c0e9c43e8ef91d90a28dd846bf5f014593bac48ed95c50aa8",
    "explain_locked_model.py":"33250d086d7540508c98692c70fda6ab8dbbddff3761c4c1cee4c1ed5c4523bb",
}
# Engineering upload bounds, NOT medical quality or diagnostic thresholds.
MAX_BYTES = 16 * 1024 * 1024
MIN_SIDE = 32
MAX_SIDE = 4096
MAX_PIXELS = 16_000_000
REPLAY_ATOL = 1e-6
GRAD_GRAPH_ATOL = 1e-4
NOTICE = ("Research demonstration only. Not a medical diagnosis. The model "
          "cannot verify MRI modality, acquisition quality, clinical suitability "
          "or whether the image is in-distribution. Probability scores are model "
          "estimates, not patient-level risk. Grad-CAM is not tumor segmentation.")


class InputValidationError(ValueError):
    """Expected client input rejection with a stable machine-readable code."""
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def reject(condition, code, message):
    if condition:
        raise InputValidationError(code, message)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_bounded(path):
    # Never allocate an arbitrarily large file before applying the limit.
    with Path(path).open("rb") as f:
        data = f.read(MAX_BYTES+1)
    reject(len(data)>MAX_BYTES,"file_too_large","Image exceeds 16 MiB.")
    return data


def inspect_image(data):
    """Inspect and verify the encoded bytes with Pillow BEFORE OpenCV decoding."""
    reject(not isinstance(data,bytes),"invalid_payload","Expected an encoded image as bytes.")
    reject(len(data)==0,"empty_file","No image data received.")
    reject(len(data)>MAX_BYTES,"file_too_large","Image exceeds 16 MiB.")
    # No support for video, SVG, DICOM, TIFF, BMP or opaque/alpha-composited PNG.
    is_jpeg = data.startswith(b"\xff\xd8\xff")
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    reject(not (is_jpeg or is_png),"unsupported_format","Only JPEG and PNG images are accepted.")
    if is_png:
        reject(len(data)<33 or data[12:16]!=b"IHDR","corrupt_image","Invalid PNG header.")
        # PNG IHDR bit depth and color type: accept 8-bit grayscale, truecolor,
        # or palette without transparency. Explicitly reject alpha channels.
        reject(data[24]!=8,"unsupported_bit_depth","Only 8-bit PNG images are accepted.")
        reject(data[25] not in (0,2,3),"unsupported_color_mode","PNG alpha channels are unsupported.")
    require(not ImageFile.LOAD_TRUNCATED_IMAGES,
            "Unsafe Pillow configuration: truncated-image acceptance enabled.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                fmt = im.format
                w,h = im.size
                mode = im.mode
                reject(fmt != ("JPEG" if is_jpeg else "PNG"),"unsupported_format","Image format mismatch.")
                reject(min(w,h)<MIN_SIDE,"image_too_small","Both dimensions must be at least 32 pixels.")
                reject(max(w,h)>MAX_SIDE or w*h>MAX_PIXELS,"image_too_large",
                       "Maximum dimensions are 4096 pixels per side and 16 million pixels in total.")
                reject(getattr(im,"n_frames",1)!=1,"animated_image","Only single-frame images are accepted.")
                reject(mode not in ("L","RGB","P") or "transparency" in im.info,
                       "unsupported_color_mode","Use an 8-bit grayscale or RGB image without transparency.")
                im.verify()
            # verify() alone does not fully decode JPEG. Reopen and load.
            with Image.open(io.BytesIO(data)) as im:
                im.load()
    except InputValidationError:
        raise
    except (Image.DecompressionBombError,Image.DecompressionBombWarning) as e:
        raise InputValidationError("image_too_large","Encoded image dimensions exceed safety limits.") from e
    except (UnidentifiedImageError,OSError,ValueError,SyntaxError,EOFError,OverflowError) as e:
        raise InputValidationError("corrupt_image","Image data could not be decoded safely.") from e
    return {"format":fmt,"encoded_width":int(w),"encoded_height":int(h),"encoded_mode":mode,"bytes":len(data)}


def decode_image(data,cv2):
    meta = inspect_image(data)
    try:
        x = cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    except cv2.error as e:
        raise InputValidationError("corrupt_image","OpenCV could not decode the image.") from e
    reject(x is None or x.ndim!=2 or x.dtype!=np.uint8,"corrupt_image","Invalid grayscale image.")
    h,w = x.shape
    reject(min(w,h)<MIN_SIDE or max(w,h)>MAX_SIDE or w*h>MAX_PIXELS,
           "invalid_dimensions","Decoded dimensions are outside accepted limits.")
    reject((w,h) not in ((meta["encoded_width"],meta["encoded_height"]),
                        (meta["encoded_height"],meta["encoded_width"])),
           "invalid_dimensions","Encoded and decoded dimensions disagree.")
    reject(int(x.max())==int(x.min()),"uniform_image","The image has no intensity variation.")
    meta.update(width=int(w),height=int(h))
    # Only warn: resolution correlates with error in this study, but is not a
    # validated clinical quality rule and does not establish MRI suitability.
    notes = []
    if max(w,h)<=256:
        notes.append("Low source resolution (longest side at most 256 pixels). This subgroup showed higher error in the study.")
    return x,meta,notes


def load_utility(name):
    p = ROOT/name
    require(sha(p)==UTILITY_SHAS[name],f"Verified utility changed: {name}. Restore the original downloaded script.")
    spec=importlib.util.spec_from_file_location(p.stem+"_verified",p)
    require(spec is not None and spec.loader is not None,f"Cannot import {name}")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def verified_module(name,path,expected_sha):
    require(sha(path)==expected_sha,f"Checksum mismatch: {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    require(spec is not None and spec.loader is not None,f"Cannot import {path}")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def png_b64(cv2,image):
    ok,data=cv2.imencode(".png",np.asarray(image,dtype=np.uint8))
    require(ok,"PNG encoding failed.")
    return base64.b64encode(data.tobytes()).decode("ascii")


class BrainVitaEngine:
    """One frozen model per process. Serialize prediction/gradient requests."""
    def __init__(self):
        self._mutex=threading.RLock()
        self._final=load_utility("evaluate_locked_test.py")
        self._exp=load_utility("explain_locked_model.py")
        cfg,model_path,prep_path,helper=self._final.load_lock()
        require(self._final.LOCK_SHA==LOCK_SHA,"Unexpected locked configuration.")
        self._cfg=cfg
        self._helper_path=helper
        import cv2
        import tensorflow as tf
        self._cv2=cv2
        self._tf=tf
        require(tf.__version__==cfg["tensorflow"] and cv2.__version__==cfg["opencv"],
                "TensorFlow/OpenCV versions differ from the verified environment.")
        gpus=tf.config.list_physical_devices("GPU")
        require(bool(gpus),"The verified GPU environment is required.")
        for g in gpus:
            # Configure before TensorFlow initializes devices. An already
            # initialized incompatible runtime fails explicitly.
            try: tf.config.experimental.set_memory_growth(g,True)
            except RuntimeError:
                require(tf.config.experimental.get_memory_growth(g) is True,
                        "GPU already initialized with incompatible memory allocation.")
        tf.keras.utils.set_random_seed(SEED)
        tf.config.experimental.enable_op_determinism()
        require(tf.keras.mixed_precision.global_policy().name=="float32","Float32 policy required.")
        self._prep=verified_module("verified_preprocessing",prep_path,cfg["preprocessing_sha256"])
        require(list(self._prep.CLASSES)==list(C) and self._prep.IMAGE_SIZE==224,
                "Input preprocessing configuration differs.")
        self._cal=verified_module("verified_calibration",helper,cfg["calibration_helper_sha256"]).calibrated_prediction
        self._model=tf.keras.models.load_model(model_path,compile=False)
        self._model.jit_compile=False
        self._model.run_eagerly=False
        require(tuple(self._model.input_shape[1:])==(224,224,3) and
                self._model.output_shape[-1]==4 and str(self._model.compute_dtype)=="float32",
                "Unexpected model shape or compute dtype.")
        self._grad=None
        self._meta={
            "model_name":"E1_Resolution","backbone":"EfficientNetB0",
            "configuration_sha256":LOCK_SHA,"model_sha256":cfg["model_sha256"],
            "preprocessing":cfg["preprocessing"],"calibration":cfg["calibration"],
            "class_order":list(C),"input_shape":[224,224,3],"batch_size":1,
            "raw_tumor_threshold":float(cfg["raw_tumor_threshold"]),
            "calibrated_tumor_threshold":float(cfg["calibrated_tumor_threshold"]),
            "tensorflow":tf.__version__,"opencv":cv2.__version__,
            "research_use_only":True,"notice":NOTICE,
        }
        self._final.load_lock() # recheck after loading
        print("BRAINVITA BACKEND: locked model loaded and verified.",flush=True,file=sys.stderr)

    def metadata(self):
        # New copy; caller cannot mutate engine configuration.
        return json.loads(json.dumps(self._meta,allow_nan=False))

    def prepare(self,data):
        x,meta,notes=decode_image(data,self._cv2)
        z=self._prep.prepare_model_input(x,"P2_Normalization")
        require(z.shape==(224,224,3) and z.dtype==np.float32 and np.isfinite(z).all()
                and z.min()>=0 and z.max()<=255,"Unexpected preprocessing output.")
        reject(float(z.max())==float(z.min()),"uniform_preprocessed_image",
               "The preprocessed image has no intensity variation.")
        return z,meta,notes

    def _raw_prediction(self,z):
        # Identical to the previously verified batch-1 inference protocol.
        ds=self._tf.data.Dataset.from_tensor_slices(z[None,...]).batch(1,drop_remainder=False).prefetch(self._tf.data.AUTOTUNE)
        p=np.asarray(self._model.predict(ds,verbose=0))
        require(p.shape==(1,4) and p.dtype==np.float32,"Unexpected inference output.")
        self._exp.normalize(p)
        return p

    def _overlay(self,z,rawmap):
        cv2=self._cv2
        hm,peak,nonzero=self._exp.heatmap(rawmap,cv2)
        gray=np.clip(np.rint(z[:,:,0]),0,255).astype(np.uint8)
        bg=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR).astype(np.float32)
        if nonzero:
            colors=cv2.applyColorMap(np.rint(hm*255).astype(np.uint8),cv2.COLORMAP_INFERNO).astype(np.float32)
            alpha=(hm*.75)[...,None]
            bg=bg*(1-alpha)+colors*alpha
        return {"png_base64":png_b64(cv2,np.rint(bg).astype(np.uint8)),
                "positive_attribution":bool(nonzero),
                "positive_peak":float(peak)}

    def _explain(self,z,raw,res):
        if self._grad is None:
            self._grad,backbone,target=self._exp.gradcam_graph(self._tf,self._model)
            require(target=="top_activation","Unexpected explanation target.")
        p,logit_p,maps,scores=self._grad(self._tf.convert_to_tensor(z[None,...]))
        p,logit_p,maps,scores=map(np.asarray,(p,logit_p,maps,scores))
        diff=float(np.max(np.abs(self._exp.normalize(p)-self._exp.normalize(raw))))
        logit_diff=float(np.max(np.abs(p-logit_p)))
        restored=self._cal(p,self._cfg)
        decisions_match=(np.array_equal(restored["binary_prediction"],res["binary_prediction"])
                         and np.array_equal(restored["predicted_class"],res["predicted_class"]))
        require(diff<=GRAD_GRAPH_ATOL and logit_diff<=REPLAY_ATOL and decisions_match and
                maps.shape==(5,7,7) and np.isfinite(maps).all() and np.isfinite(scores).all(),
                "Grad-CAM graph verification failed; prediction must not be presented with an unverified explanation.")
        pred=str(res["predicted_class"][0])
        subtype=None
        if bool(res["binary_prediction"][0]):
            subtype=self._overlay(z,maps[2+TUMOR.index(C.index(pred))])
            subtype["label"]=pred
        return {"method":"Grad-CAM","target_layer":"top_activation",
                "feature_map_shape":[7,7,1280],"graph_probability_difference":diff,
                "graph_decisions_match":True,
                "tumor":self._overlay(z,maps[0]),
                "notumor":self._overlay(z,maps[1]),
                "subtype":subtype,
                "notice":"Independently normalized positive attribution maps; not tumor boundaries, proof of localization, or clinical findings."}

    def predict_bytes(self,data:bytes,*,include_explanation:bool=False,include_preview:bool=False):
        if not isinstance(include_explanation,bool) or not isinstance(include_preview,bool):
            raise ValueError("Options must be booleans.")
        start=time.perf_counter()
        z,meta,notes=self.prepare(data)
        with self._mutex:
            raw=self._raw_prediction(z)
            res=self._cal(raw,self._cfg)
            p=self._exp.normalize(res["probabilities"])[0]
            flag=bool(res["binary_prediction"][0])
            predicted=str(res["predicted_class"][0])
            require((predicted!="notumor")==flag,"Invalid binary-first decision.")
            raw_p=self._exp.normalize(raw)[0]
            cond=res["conditional_subtype_probabilities"][0]
            output={
                "schema_version":"1.0","model":self.metadata(),
                "input":meta,"warnings":notes,
                "prediction":{
                    "class":predicted,"tumor_flag":flag,
                    "calibrated_tumor_probability":float(res["tumor_probability"][0]),
                    "raw_tumor_probability":float(res["raw_tumor_probability"][0]),
                    "calibrated_class_probabilities":{c:float(p[i]) for i,c in enumerate(C)},
                    "raw_class_probabilities":{c:float(raw_p[i]) for i,c in enumerate(C)},
                    "conditional_subtype_probabilities":{C[k]:float(cond[i]) for i,k in enumerate(TUMOR)} if flag else None,
                },
                "model_input_png_base64":None,
                "explanation":None,
            }
            if include_preview or include_explanation:
                output["model_input_png_base64"]=png_b64(self._cv2,np.rint(z[:,:,0]).astype(np.uint8))
            if include_explanation:
                output["explanation"]=self._explain(z,raw,res)
        output["elapsed_seconds"]=time.perf_counter()-start
        # Reject any unexpected NaN/Inf rather than returning invalid JSON.
        json.dumps(output,allow_nan=False)
        return output


def _encoded(fmt,*,size=(96,96),mode="L",transparent=False):
    # Synthetic fixtures only: no dataset or external images.
    w,h=size
    a=np.tile(np.linspace(0,255,w,dtype=np.uint8),(h,1))
    if mode=="L":
        im=Image.fromarray(a)
    elif mode=="RGB":
        im=Image.fromarray(np.repeat(a[:,:,None],3,axis=2))
    elif mode=="RGBA":
        im=Image.fromarray(np.repeat(a[:,:,None],4,axis=2))
    elif mode=="I;16":
        im=Image.fromarray(a.astype(np.uint16)*257)
    else:
        im=Image.fromarray(a).convert(mode)
    f=io.BytesIO()
    kwargs={"transparency":0} if transparent else {}
    im.save(f,format=fmt,**kwargs)
    return f.getvalue()


def _expect_error(fn,expected):
    try: fn()
    except InputValidationError as e:
        require(e.code==expected,f"Expected {expected}, received {e.code}: {e}")
        return
    raise AssertionError(f"Invalid input accepted: {expected}")


def input_tests():
    fixtures=[
        (b"","empty_file"),(b"plain text document","unsupported_format"),
        (b"x"*(MAX_BYTES+1),"file_too_large"),
        (_encoded("GIF"),"unsupported_format"),
        (_encoded("BMP"),"unsupported_format"),
        (b"\x89PNG\r\n\x1a\n","corrupt_image"),
        (_encoded("JPEG")[:16],"corrupt_image"),
        (_encoded("PNG",size=(16,96)),"image_too_small"),
        (_encoded("PNG",size=(4097,64)),"image_too_large"),
        (_encoded("PNG",mode="I;16"),"unsupported_bit_depth"),
        (_encoded("PNG",mode="RGBA"),"unsupported_color_mode"),
        (_encoded("PNG",transparent=True),"unsupported_color_mode"),
    ]
    for data,code in fixtures:
        _expect_error(lambda:inspect_image(data),code)
        print(f"Reject {code:26s}: PASS",flush=True)
    for fmt,mode in [("JPEG","L"),("JPEG","RGB"),("PNG","L"),("PNG","RGB")]:
        meta=inspect_image(_encoded(fmt,mode=mode))
        require(meta["format"]==fmt and meta["encoded_width"]==96 and meta["encoded_height"]==96,
                "Accepted input metadata mismatch.")
        print(f"Accept {fmt:4s} {mode:3s}: PASS",flush=True)
    print("INPUT VALIDATION TESTS: PASSED (16 encoded-file checks)",flush=True)


def smoke_test():
    input_tests()
    engine=BrainVitaEngine()
    d,cal=engine._exp.load_reference(engine._final,engine._cfg,engine._helper_path,smoke=True)
    rows=[]
    first=None
    for entry in d.to_dict("records"):
        path=(ROOT/"reconstructed_dataset"/entry["path"]).resolve()
        require(path.is_relative_to((ROOT/"reconstructed_dataset/Validation").resolve()),"Non-validation path.")
        require(sha(path)==entry["sha256"],"Validation image checksum mismatch.")
        data=read_bounded(path)
        z,meta,_=engine.prepare(data)
        disk_image=engine._cv2.imread(str(path),engine._cv2.IMREAD_GRAYSCALE)
        require(disk_image is not None,"Unable to read validation image.")
        disk_z=engine._prep.prepare_model_input(disk_image,"P2_Normalization")
        require(np.array_equal(z,disk_z),"Upload byte decoding differs from locked disk preprocessing.")
        result=engine.predict_bytes(data,include_explanation=True)
        q=result["prediction"]
        expected=cal(np.array([[entry["raw_prob_"+c] for c in C]],dtype=np.float64),engine._cfg)
        ref_raw=engine._exp.normalize(np.array([[entry["raw_prob_"+c] for c in C]]))[0]
        diff=float(np.max(np.abs(np.array([q["raw_class_probabilities"][c] for c in C])-ref_raw)))
        caldiff=float(np.max(np.abs(np.array([q["calibrated_class_probabilities"][c] for c in C])-expected["probabilities"][0])))
        require(diff<=REPLAY_ATOL and caldiff<=REPLAY_ATOL and
                q["class"]==str(expected["predicted_class"][0]) and
                q["tumor_flag"]==bool(expected["binary_prediction"][0]),"Backend replay mismatch.")
        require(result["explanation"]["graph_decisions_match"],"Unverified attribution result.")
        for item in [result["model_input_png_base64"],result["explanation"]["tumor"]["png_base64"],
                     result["explanation"]["notumor"]["png_base64"]]:
            decoded=base64.b64decode(item,validate=True)
            with Image.open(io.BytesIO(decoded)) as im:
                require(im.format=="PNG" and im.size==(224,224),"Invalid returned preview/heatmap.")
        require((result["explanation"]["subtype"] is not None)==q["tumor_flag"],
                "Subtype explanation applicability mismatch.")
        if first is None:
            first=(data,result)
        rows.append(dict(path=entry["path"],category=entry["category"],expected_class=str(expected["predicted_class"][0]),
                         predicted_class=q["class"],max_raw_probability_difference=diff,
                         max_calibrated_probability_difference=caldiff,
                         graph_difference=result["explanation"]["graph_probability_difference"],
                         test="PASS"))
        print(f'{entry["category"]:22s} | {q["class"]:10s} | raw diff={diff:.3g} | cal diff={caldiff:.3g} | PASS',flush=True)

    data,result=first
    repeat=engine.predict_bytes(data)
    require(repeat["prediction"]==result["prediction"] and repeat["explanation"] is None and
            repeat["model_input_png_base64"] is None,"Repeat request mismatch or unexpected image data.")
    # Empty/invalid data must be rejected publicly; uniform decoded images
    # are rejected before network inference, rather than classified.
    f=io.BytesIO();Image.new("L",(96,96),0).save(f,format="PNG")
    _expect_error(lambda:engine.predict_bytes(f.getvalue()),"uniform_image")
    _expect_error(lambda:engine.predict_bytes(b""),"empty_file")
    print("Repeated request / optional output / invalid-content rejection: PASS",flush=True)
    engine._final.load_lock()
    out=ROOT/"results/backend_verification"/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out/"request_verification.csv",index=False)
    summary={"status":"PASSED","scope":"validation-only backend smoke test",
             "validation_images":len(rows),"encoded_input_tests":16,"decision_mismatches":0,
             "max_raw_probability_difference":max(r["max_raw_probability_difference"] for r in rows),
             "max_calibrated_probability_difference":max(r["max_calibrated_probability_difference"] for r in rows),
             "max_gradient_graph_difference":max(r["graph_difference"] for r in rows),
             "repeat_request_match":True,"optional_output_verified":True,"rejection_tests_verified":True,
             "configuration_sha256":LOCK_SHA,"testing_partition_accessed":False}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("="*65)
    print("BACKEND SMOKE TEST: PASSED")
    print(json.dumps(summary,indent=2))
    print("Reports saved to:",out)
    print("No dataset or model modifications. No training. Testing partition not accessed.")
    print("="*65)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-tests",action="store_true")
    group.add_argument("--smoke-test",action="store_true")
    group.add_argument("--image",type=Path)
    args=ap.parse_args()
    if args.input_tests:
        input_tests()
    elif args.smoke_test:
        smoke_test()
    else:
        try:
            p=read_bounded(args.image)
            inspect_image(p)
            engine=BrainVitaEngine()
            result=engine.predict_bytes(p)
            print(json.dumps(result,indent=2,allow_nan=False))
        except InputValidationError as e:
            print(json.dumps({"error":{"code":e.code,"message":e.message}}),file=sys.stderr)
            sys.exit(2)


if __name__=="__main__":
    main()
