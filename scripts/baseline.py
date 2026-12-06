import sys, json, hashlib, subprocess, datetime, pathlib
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score

NAME = sys.argv[1] if len(sys.argv) > 1 else "clip_vith14_raw"
X = np.load(f"embeddings/{NAME}.npy")
meta = json.load(open(f"embeddings/{NAME}.json"))
print("embeddings:", NAME)
assert hashlib.sha256(X.tobytes()).hexdigest() == meta["embeddings_sha256"], "embedding file changed"
man = pd.read_csv("data/dataset_manifest.csv")
assert len(man) == X.shape[0] == 912

Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
row = {(s, f): i for i, (s, f) in enumerate(zip(man.species, man.filename))}
SPLITS = sys.argv[2] if len(sys.argv) > 2 else "splits_v3.csv"  # canonical splits (splits.csv = v2 reference)
OUT, TAG = {"splits_v3.csv": ("results/v3", ""), "splits.csv": ("results", ""),
            "splits_v3_37cls.csv": ("results/v3", "_37cls")}.get(
    SPLITS, ("results/dupsens", "_" + pathlib.Path(SPLITS).stem.removeprefix("splits_")))
splits = pd.read_csv(f"data/{SPLITS}")
classes = sorted(splits.species.unique())  # the classes present in the split file (38, or 37 without T. araneus)
cidx = {c: k for k, c in enumerate(classes)}

def run(df, col):
    tr, te = df[df[col] == "train"], df[df[col] == "test"]
    itr = np.array([row[k] for k in zip(tr.species, tr.filename)])
    ite = np.array([row[k] for k in zip(te.species, te.filename)])
    ytr = np.array([cidx[s] for s in tr.species])
    yte = np.array([cidx[s] for s in te.species])
    P = np.stack([Xn[itr[ytr == k]].mean(0) for k in range(len(classes))])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    pred = (Xn[ite] @ P.T).argmax(1)
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro"), len(ite)

results = []
for seed, df in splits.groupby("seed"):
    for col in ("naive", "grouped"):
        acc, f1, n = run(df, col)
        results.append(dict(seed=int(seed), split=col, acc=acc, macro_f1=f1, n_test=n))
res = pd.DataFrame(results)
print(res.to_string(index=False))
print(res.groupby("split")[["acc", "macro_f1"]].agg(["mean", "std"]).round(4))

pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
res.to_csv(f"{OUT}/baseline_{NAME}{TAG}.csv", index=False)
model = " ".join(str(meta[k]) for k in ("model", "pretrained") if k in meta)
json.dump(dict(method=f"frozen {model}, nearest prototype, train split only, no tuning",
               embeddings=NAME, splits=SPLITS, embeddings_sha256=meta["embeddings_sha256"], git_commit=commit,
               date=datetime.datetime.now().isoformat()),
          open(f"{OUT}/baseline_{NAME}{TAG}.json", "w"), indent=2)