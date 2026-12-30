from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from preprocessing import preprocess_image
root=Path(__file__).resolve().parent
val=(root/"reconstructed_dataset/Validation").resolve()
base=root/"results/p2_vulnerability"
out=base/"visual_review"
out.mkdir(exist_ok=True)
files=list((root/"results/cnn_robustness_audit/P2_Normalization").glob("*_predictions.csv"))
if len(files)!=12: raise ValueError("Expected 12 prediction files")
data={}
for f in files:
    d=pd.read_csv(f).set_index("path").sort_index()
    if len(d)!=977 or not d.index.is_unique: raise ValueError(f)
    data[f.name.split("_")[0]]=d
b=data["R0"]
r=data["R2"]
stable=pd.Series(True,index=b.index)
miss=pd.Series(0,index=b.index)
for i in range(12):
    d=data[f"R{i}"]
    if not d.true_class.equals(b.true_class): raise ValueError("Manifest mismatch")
    stable &= d.predicted_class.eq(b.true_class) & d.binary_prediction.eq(1)
    miss += d.binary_prediction.eq(0).astype(int)
def read(p):
    path=(val.parent/p).resolve()
    if not path.is_relative_to(val): raise ValueError(p)
    a=cv2.imread(str(path),0)
    if a is None: raise ValueError(p)
    return a
cases=pd.read_csv(base/"missed_images.csv").path.tolist()
if len(cases)!=16 or set(cases)!=set(b.index[(miss>0)&b.binary_true.eq(1)]): raise ValueError("Check missed image list")
cases.sort(key=lambda p:-miss[p])
used=set()
pairs=[]
for p in cases:
    a=read(p)
    label=b.at[p,"true_class"]
    candidates=b.index[stable & b.true_class.eq(label)]
    def score(q):
        if q not in shapes: shapes[q]=read(q).shape
        return np.linalg.norm(np.log(np.array(shapes[q])/a.shape))
    shapes={}
    q=min((q for q in candidates if q not in used),key=score)
    used.add(q)
    pairs.append((p,q))
counts=b.loc[b.binary_true.eq(1),["true_class"]].copy()
counts["max_side"]=[max(read(p).shape) for p in counts.index]
counts["ever_missed"]=miss.loc[counts.index].gt(0)
counts["always_missed"]=miss.loc[counts.index].eq(12)
counts["size"]=np.where(counts.max_side<=256,"<=256",">256")
summary=counts.groupby(["true_class","size"]).agg(images=("max_side","size"),ever_missed=("ever_missed","sum"),always_missed=("always_missed","sum"))
print(summary)
summary.to_csv(out/"resolution_summary.csv")
pd.DataFrame(pairs,columns=["case","control"]).to_csv(out/"pairs.csv",index=False)
for i,pair in enumerate(pairs,1):
    fig,axes=plt.subplots(2,4,figsize=(14,8),layout="constrained")
    for row,p in enumerate(pair):
        a=read(p)
        imgs=[a,preprocess_image(a,"P1_Resize"),preprocess_image(a,"P2_Normalization"),preprocess_image(cv2.GaussianBlur(a,(5,5),1.2),"P2_Normalization")]
        for j,(ax,img) in enumerate(zip(axes[row],imgs)):
            ax.imshow(img,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.axis("off")
            title=[f"{'Case' if row==0 else 'Control'}: {Path(p).stem}","Resize only","R0: P2","R2: blur then P2"][j]
            if j>=2:
                t=(b if j==2 else r).loc[p]
                title+=f"\n{t.predicted_class} | P(tumor) {t.tumor_probability:.2%}"
            elif j==0: title+=f"\n{a.shape[1]} x {a.shape[0]} | misses {miss[p]}/12"
            ax.set_title(title,fontsize=11)
    fig.suptitle(f"Pair {i:02} | Dataset label: {b.at[p,'true_class']} | Validation",fontsize=16)
    fig.savefig(out/f"pair_{i:02}.png",dpi=145)
    plt.close(fig)
print("Saved 16 pairs:",out)
