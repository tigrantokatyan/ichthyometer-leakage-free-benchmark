"""Per-source accuracy breakdown (pretraining-overlap check).

Usage: python scripts/by_source.py [embedding names...] [splits file]  (defaults: the 4 padded backbones, splits_v3.csv)

Same classifier as baseline.py (grouped split, prototypes from train, 38-way nearest prototype on test);
the test predictions are then split by image source (`scheme` in dataset_manifest.csv):
  image_box : authors' angler photos (`<species>_image_<n>_box<k>`)
  web_like  : original_segmented, roboflow_like, other_box, other
  image_box_mixed : image_box test images of species that also have web-like images
                    (same species mix as web_like, to separate source from species difficulty)
"""
import sys, json, hashlib, subprocess, datetime, pathlib
import numpy as np, pandas as pd

ARGS = sys.argv[1:]
SPLITS = next((a for a in ARGS if a.endswith(".csv")), "splits_v3.csv")
NAMES = [a for a in ARGS if not a.endswith(".csv")] or ["clip_vith14_padsq", "bioclip_padsq", "bioclip2_padsq", "dinov2_vitl14_padsq"]
OUT, TAG = {"splits_v3.csv": ("results/v3", ""), "splits.csv": ("results", "")}.get(
    SPLITS, ("results/dupsens", "_" + pathlib.Path(SPLITS).stem.removeprefix("splits_")))
WEB = {"original_segmented", "roboflow_like", "other_box", "other"}

man = pd.read_csv("data/dataset_manifest.csv")
assert len(man) == 912
row = {(s, f): i for i, (s, f) in enumerate(zip(man.species, man.filename))}
classes = sorted(man.species.unique())
cidx = {c: k for k, c in enumerate(classes)}
splits = pd.read_csv(f"data/{SPLITS}")
assert set(splits.scheme) <= WEB | {"image_box"}
mixed_species = set(man[man.scheme.isin(WEB)].species)

recs = []
for name in NAMES:
    X = np.load(f"embeddings/{name}.npy")
    meta = json.load(open(f"embeddings/{name}.json"))
    assert hashlib.sha256(X.tobytes()).hexdigest() == meta["embeddings_sha256"], f"{name} changed"
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    for seed, df in splits.groupby("seed"):
        tr, te = df[df.grouped == "train"], df[df.grouped == "test"]
        itr = np.array([row[k] for k in zip(tr.species, tr.filename)])
        ytr = np.array([cidx[s] for s in tr.species])
        P = np.stack([Xn[itr[ytr == k]].mean(0) for k in range(len(classes))])
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        ite = np.array([row[k] for k in zip(te.species, te.filename)])
        ok = (Xn[ite] @ P.T).argmax(1) == np.array([cidx[s] for s in te.species])
        is_box = (te.scheme == "image_box").to_numpy()
        groups = {"all": np.ones_like(is_box), "image_box": is_box, "web_like": ~is_box,
                  "image_box_mixed": is_box & te.species.isin(mixed_species).to_numpy()}
        groups.update({s: (te.scheme == s).to_numpy() for s in sorted(WEB - {"other"})})  # "other": 1 file
        for g, m in groups.items():
            if m.sum():
                recs.append(dict(embeddings=name, seed=int(seed), group=g, n_test=int(m.sum()), acc=ok[m].mean()))

res = pd.DataFrame(recs)
order = ["all", "image_box", "web_like", "image_box_mixed"] + sorted(WEB - {"other"})
summ = (res.groupby(["group", "embeddings"]).agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                                                  n_seeds=("acc", "size"),
                                                  n_test_min=("n_test", "min"), n_test_max=("n_test", "max"))
        .reset_index())
summ["group"] = pd.Categorical(summ.group, order)
summ["embeddings"] = pd.Categorical(summ.embeddings, NAMES)
summ = summ.sort_values(["group", "embeddings"])

# paired advantage of each backbone over CLIP, per seed, within each group
wide = res.pivot_table(index=["group", "seed"], columns="embeddings", values="acc")
ref = NAMES[0]
adv = pd.concat({n: (wide[n] - wide[ref]) for n in NAMES[1:]}, axis=1).groupby("group").agg(["mean", "std"])
adv = adv.reindex([g for g in order if g in adv.index])

pd.set_option("display.width", 220)
print(f"species with web-like images ({len(mixed_species)}): {', '.join(sorted(mixed_species))}\n")
print("test images per seed:")
print(res[res.embeddings == ref].pivot(index="seed", columns="group", values="n_test")
      .reindex(columns=[g for g in order if g in set(res.group)]).fillna(0).astype(int).to_string(), "\n")
print("accuracy (%), mean ± std over seeds:")
t = summ.assign(cell=lambda d: (100 * d.acc_mean).round(1).astype(str) + " ± " + (100 * d.acc_std).round(1).astype(str))
print(t.pivot(index="group", columns="embeddings", values="cell").to_string(), "\n")
print(f"advantage over {ref} (percentage points, paired by seed):")
print((100 * adv).round(1).to_string())

pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)
res.to_csv(f"{OUT}/by_source_runs{TAG}.csv", index=False)
summ.to_csv(f"{OUT}/by_source_summary{TAG}.csv", index=False)
adv.columns = [f"{a}_{b}" for a, b in adv.columns]
adv.to_csv(f"{OUT}/by_source_advantage_vs_{ref}{TAG}.csv")
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump(dict(method="baseline.py classifier (grouped split, 38-way nearest prototype), accuracy split by image source",
               embeddings=NAMES, splits=SPLITS, web_like_schemes=sorted(WEB), mixed_species=sorted(mixed_species),
               git_commit=commit, date=datetime.datetime.now().isoformat()),
          open(f"{OUT}/by_source{TAG}.json", "w"), indent=2)
