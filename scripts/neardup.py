"""Near-duplicate candidates across the grouped train/test split.

Usage: python scripts/neardup.py

For every seed of the grouped split, all same-species pairs with one image in train and one in test
are scored by cosine similarity (dinov2_vitl14_padsq primary, clip_vith14_padsq second opinion).
Outputs:
  results/neardup_counts.csv      pairs above each threshold, per backbone, seed and pair type
  results/neardup_candidates.csv  every distinct cross-split pair (any seed) with both cosines
  results/neardup_pairs/pair_XX.png  top candidates side by side, for checking by eye
A high score is only a candidate. Nothing here decides that two images are duplicates.
"""
import json, hashlib, pathlib, shutil
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

PRIMARY, SECOND = "dinov2_vitl14_padsq", "clip_vith14_padsq"
THRESHOLDS = (0.95, 0.97, 0.99)
N_TOP, N_TOP_WEB = 20, 10
OUT = pathlib.Path("results/neardup_pairs")

man = pd.read_csv("data/dataset_manifest.csv")
assert len(man) == 912
row = {(s, f): i for i, (s, f) in enumerate(zip(man.species, man.filename))}
splits = pd.read_csv("data/splits.csv")


def load(name):
    X = np.load(f"embeddings/{name}.npy")
    meta = json.load(open(f"embeddings/{name}.json"))
    assert hashlib.sha256(X.tobytes()).hexdigest() == meta["embeddings_sha256"], f"{name} changed"
    return X / np.linalg.norm(X, axis=1, keepdims=True)


S = {n: load(n) @ load(n).T for n in (PRIMARY, SECOND)}
web = (man.scheme != "image_box").to_numpy()


def pair_type(i, j):
    return {0: "box-box", 1: "box-web", 2: "web-web"}[int(web[i]) + int(web[j])]


counts, pairs = [], {}
for seed, df in splits.groupby("seed"):
    for sp, g in df.groupby("species"):
        tr = [row[(sp, f)] for f in g[g.grouped == "train"].filename]
        te = [row[(sp, f)] for f in g[g.grouped == "test"].filename]
        for i in tr:
            for j in te:
                key = (min(i, j), max(i, j))
                p = pairs.setdefault(key, dict(i=key[0], j=key[1], species=sp, seeds=[]))
                p["seeds"].append(int(seed))
    for name, M in S.items():
        cross = [(p["i"], p["j"]) for p in pairs.values() if p["seeds"] and p["seeds"][-1] == seed]
        types = np.array([pair_type(i, j) for i, j in cross])
        sims = np.array([M[i, j] for i, j in cross])
        for t in ("all", "box-box", "box-web", "web-web"):
            m = np.ones(len(sims), bool) if t == "all" else types == t
            counts.append(dict(embeddings=name, seed=int(seed), pair_type=t, n_pairs=int(m.sum()),
                               p99=float(np.percentile(sims[m], 99)) if m.any() else np.nan,
                               **{f"n_ge_{th}": int((sims[m] >= th).sum()) for th in THRESHOLDS}))

cand = pd.DataFrame(pairs.values())
cand["cos_" + PRIMARY] = [S[PRIMARY][i, j] for i, j in zip(cand.i, cand.j)]
cand["cos_" + SECOND] = [S[SECOND][i, j] for i, j in zip(cand.i, cand.j)]
cand["file_a"], cand["file_b"] = man.filename[cand.i].values, man.filename[cand.j].values
cand["scheme_a"], cand["scheme_b"] = man.scheme[cand.i].values, man.scheme[cand.j].values
cand["photo_a"], cand["photo_b"] = man.photo_key[cand.i].values, man.photo_key[cand.j].values
cand["pair_type"] = [pair_type(i, j) for i, j in zip(cand.i, cand.j)]
cand["n_seeds_cross"] = cand.seeds.str.len()
cand["seeds"] = cand.seeds.map(lambda s: " ".join(map(str, s)))
cand = cand.sort_values("cos_" + PRIMARY, ascending=False).reset_index(drop=True)
cand["rank_" + SECOND] = cand["cos_" + SECOND].rank(ascending=False, method="min").astype(int)

# top N by the primary backbone, plus the top web-involving pairs not already included
top = cand.head(N_TOP)
web_extra = cand[(cand.pair_type != "box-box") & ~cand.index.isin(top.index)].head(N_TOP_WEB)
show = pd.concat([top, web_extra])


def side_by_side(a, b, caption, path, h=300):
    ims = []
    for f in (a, b):
        im = Image.open(f).convert("RGB")
        ims.append(im.resize((max(1, round(im.width * h / im.height)), h)))
    W = ims[0].width + ims[1].width + 30
    canvas = Image.new("RGB", (max(W, 900), h + 22 * len(caption) + 10), "white")
    canvas.paste(ims[0], (10, 10))
    canvas.paste(ims[1], (20 + ims[0].width, 10))
    d = ImageDraw.Draw(canvas)
    for k, line in enumerate(caption):
        d.text((10, h + 16 + 22 * k), line, fill="black")
    canvas.save(path)


if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
show = show.reset_index().rename(columns={"index": "rank_" + PRIMARY})
show["rank_" + PRIMARY] += 1
show.insert(0, "image", [f"pair_{k:02d}.png" for k in range(1, len(show) + 1)])
for r in show.itertuples():
    side_by_side(f"dataset/{r.species}/{r.file_a}", f"dataset/{r.species}/{r.file_b}",
                 [f"{r.image}  {r.species}  [{r.pair_type}]  cross-split in seeds: {r.seeds}",
                  f"cos DINOv2 {getattr(r, 'cos_' + PRIMARY):.4f} (rank {getattr(r, 'rank_' + PRIMARY)})   "
                  f"cos CLIP {getattr(r, 'cos_' + SECOND):.4f} (rank {getattr(r, 'rank_' + SECOND)})",
                  f"A: {r.file_a}  ({r.scheme_a})",
                  f"B: {r.file_b}  ({r.scheme_b})"],
                 OUT / r.image)

counts = pd.DataFrame(counts)
counts.to_csv("results/neardup_counts.csv", index=False)
cand.drop(columns=["i", "j"]).to_csv("results/neardup_candidates.csv", index=False)
show.drop(columns=["i", "j"]).to_csv(OUT / "index.csv", index=False)

pd.set_option("display.width", 220)
print("cross-split same-species pairs above threshold, mean over 5 seeds (min-max):")
agg = counts.groupby(["embeddings", "pair_type"]).agg(
    n_pairs=("n_pairs", "mean"), p99=("p99", "mean"),
    **{f">={th}": (f"n_ge_{th}", lambda s: f"{s.mean():.1f} ({s.min()}-{s.max()})") for th in THRESHOLDS})
print(agg.round(3).to_string(), "\n")
print(f"distinct pairs ever cross-split: {len(cand)}")
for th in THRESHOLDS:
    print(f"  distinct pairs >= {th}: DINOv2 {(cand['cos_' + PRIMARY] >= th).sum()}, "
          f"CLIP {(cand['cos_' + SECOND] >= th).sum()}, both {((cand['cos_' + PRIMARY] >= th) & (cand['cos_' + SECOND] >= th)).sum()}")
print(f"\nsaved {len(show)} pair images to {OUT}/ (top {N_TOP} by DINOv2 + up to {N_TOP_WEB} more web-involving pairs):")
cols = ["image", "species", "pair_type", "cos_" + PRIMARY, "cos_" + SECOND, "rank_" + SECOND, "n_seeds_cross", "file_a", "file_b"]
print(show[cols].round(4).to_string(index=False))
