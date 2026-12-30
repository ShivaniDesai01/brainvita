from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from preprocessing import preprocess_image
from acquisition_augmentation import EXPERIMENTS, prepare_augmented_input

root = Path(__file__).resolve().parent
train = (root / "reconstructed_dataset/Training").resolve()
out = root / "results/augmentation_audit/quantitative"
out.mkdir(parents=True, exist_ok=True)
paths = sorted(p for p in train.glob("*/*") if p.suffix.lower() in {".jpg",".jpeg",".png"})
assert len(paths) == 4552 and all(p.resolve().is_relative_to(train) for p in paths)
rows = []
def edge(x):
    return cv2.Laplacian(x, cv2.CV_32F).var()

for i,p in enumerate(paths):
    x = cv2.imread(str(p), 0)
    if x is None: raise ValueError(p)
    base = preprocess_image(x, "P2_Normalization")
    mask = (base > 0) & (base < 255)
    e = edge(base)
    for rep in range(3):
        seed = 420000 + 3*i + rep
        for exp in EXPERIMENTS[1:]:
            y = prepare_augmented_input(x, exp, seed, training=True)[:,:,0].astype(np.uint8)
            d = cv2.absdiff(base,y)
            rows.append(dict(path=str(p.relative_to(train.parent)),label=p.parent.name,
                size="<=256" if max(x.shape)<=256 else ">256",experiment=exp,seed=seed,
                changed_pct=100*float(d.any()),mae=d.mean(),
                edge_ratio=edge(y)/e if e else np.nan,
                new_extreme_pct=100*np.mean((y[mask]==0)|(y[mask]==255)) if mask.any() else np.nan))
    if (i+1)%500==0: print("Processed",i+1,flush=True)
df=pd.DataFrame(rows)
df.to_csv(out/"draws.csv",index=False)
for key in [[],["size"],["label"],["label","size"]]:
    summary=df.groupby(["experiment"]+key).agg(
        images=("path","nunique"),changed_pct=("changed_pct","mean"),
        median_mae=("mae","median"),p95_mae=("mae",lambda a:a.quantile(.95)),
        p05_edge_ratio=("edge_ratio",lambda a:a.quantile(.05)),
        p95_new_extreme_pct=("new_extreme_pct",lambda a:a.quantile(.95)))
    summary.to_csv(out/("_".join(key or ["overall"])+".csv"))
    if len(key)<2: print(summary.round(3).to_string())
worst=df[df.experiment=="E3_Combined"].sort_values("edge_ratio").drop_duplicates("path").head(10)
worst.to_csv(out/"lowest_edge_cases.csv",index=False)
print(worst.round(3).to_string(index=False))
print("Saved:",out)
