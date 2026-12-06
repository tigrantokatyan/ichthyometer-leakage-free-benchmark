r"""Recompute every number used in paper/main.tex and its tables from the results files.

Usage: python scripts/check_claims.py
Prints one line per quantity; paper/claims_check.md refers to these lines. Nothing is written.
"""
import json
import numpy as np, pandas as pd
from PIL import Image

V3 = "results/v3"
BB = ["clip_vith14", "bioclip", "bioclip2", "dinov2_vitl14"]


def acc(name, split="grouped", d=V3):
    b = pd.read_csv(f"{d}/baseline_{name}.csv")
    b = b[b.split == split].set_index("seed")
    return 100 * b.acc, b


def ms(s, nd=1):
    return f"{s.mean():.{nd}f} ± {s.std():.{nd}f}"


print("== dataset ==")
man = pd.read_csv("data/dataset_manifest.csv")
fx = pd.read_csv("data/data_fixes.csv")
ex = {(r.folder, r.filename) for r in fx.itertuples() if r.action == "exclude"}
kept = man[[(s, f) not in ex for s, f in zip(man.species, man.filename)]]
print("folders", man.species.nunique(), "| crops per folder", sorted(man.groupby("species").size().unique()),
      "| total", len(man), "| retained", len(kept))
print("schemes (retained)", kept.scheme.value_counts().to_dict())
web = kept[kept.scheme != "image_box"]
print("web-like crops", len(web), "in", web.species.nunique(), "categories; other_box+other =",
      int((web.scheme == "other_box").sum() + (web.scheme == "other").sum()))
print("photo groups", json.load(open("results/photo_group_counts.json")))
asp = [max(Image.open(f"dataset/{s}/{f}").size) / min(Image.open(f"dataset/{s}/{f}").size) for s, f in zip(man.species, man.filename)]
print(f"aspect median {np.median(asp):.2f}, exactly square {sum(a == 1 for a in asp)}, 1/median = {100 / np.median(asp):.1f}%")
for sp, w in [("Labrus merula", "viridis"), ("Spicara maena", "smaris"), ("Pagellus erythrinus", "acarne")]:
    print(f"mixed name {sp}: {int(man[man.species == sp].filename.str.contains(w, case=False).sum())} files named *{w}*")
pairs = pd.read_csv("results/same_picture_pairs.csv")
print(f"same-picture pairs {len(pairs)}: SSIM {pairs.ssim.min():.3f}-{pairs.ssim.max():.3f}, dHash {pairs.dhash_bits.min()}-{pairs.dhash_bits.max()}")
im = pd.read_csv("results/neardup_imgsim.csv")
oth = im[im.pair.astype(int) > 7]
print(f"other examined candidates: {len(oth)} pairs, max SSIM {oth.ssim.max():.3f}, min dHash {oth.dhash_bits.min()}")
e = pd.read_csv("results/dup_edges.csv")
print("pairs with DINOv2 cos >= 0.97:", int((e.cos >= 0.97).sum()), "| of which already same photo_key:",
      int(((e.cos >= 0.97) & e.same_photo_key).sum()))
s3 = pd.read_csv("data/splits_v3.csv")
c = s3.groupby(["seed", "species", "grouped"]).size().unstack()
print("v3 per class: train", c.train.min(), "-", c.train.max(), "| val", c.val.min(), "-", c.val.max(), "| test", c.test.min(), "-", c.test.max(),
      "| test per seed", sorted(s3[s3.grouped == "test"].groupby("seed").size().unique()))

print("\n== baseline (std over 5 seeds) ==")
gain = {}
for n in BB:
    r, _ = acc(f"{n}_raw"); p, pb = acc(f"{n}_padsq")
    nv, _ = acc(f"{n}_padsq", "naive"); rn, _ = acc(f"{n}_raw", "naive")
    f1p = 100 * pb.macro_f1
    gain[n] = (p - r).mean()
    d = nv - p; dr = rn - r
    print(f"{n:14s} padsq {ms(p)} | raw {ms(r)} | gain {gain[n]:+.1f} | macroF1 padsq {f1p.mean():.1f} | "
          f"naive padsq {ms(nv)} gap {d.mean():+.1f} ({d.min():+.1f}..{d.max():+.1f}) | raw gap {dr.mean():+.1f} | n_test {sorted(pb.n_test.unique())}")
    a37, b37 = acc(f"{n}_padsq_37cls")
    print(f"{'':14s} 37 classes {ms(a37)} (diff {(a37 - p).mean():+.1f}) n_test {sorted(b37.n_test.unique())}")
for v in ("raw", "padsq"):
    a, _ = acc(f"clip_vith14_{v}_adapter")
    print(f"adapter {v}: {ms(a)}")
a37, _ = acc("clip_vith14_padsq_adapter_37cls"); print(f"adapter padsq 37 classes: {ms(a37)}")

print("\n== few-shot / AUROC (std over 50 runs) ==")
for n in BB:
    f = pd.read_csv(f"{V3}/fewshot_{n}_padsq_runs.csv"); f["k"] = f.k.astype(str)
    u = f.groupby(["k", "seed", "partition"])[["acc_new", "acc_old", "auroc_all", "auroc_noceph"]].mean() * 1
    g = lambda k, col, sc=100, nd=1: ms(sc * u.loc[k][col], nd)
    k1, k5, ka = (100 * u.loc[k].acc_new.mean() for k in ("1", "5", "all"))
    print(f"{n:14s} new k1 {g('1','acc_new')} k5 {g('5','acc_new')} all {g('all','acc_new')} | recovered {(k5 - k1) / (ka - k1) * 100:.0f}% | "
          f"old k1 {100*u.loc['1'].acc_old.mean():.1f} k5 {100*u.loc['5'].acc_old.mean():.1f} all {100*u.loc['all'].acc_old.mean():.1f} | "
          f"AUROC {g('all','auroc_all',1,3)} noceph {g('all','auroc_noceph',1,3)} | runs {len(u.loc['all'])}")

print("\n== by source (5 seeds; BioCLIP 2 - CLIP paired) ==")
r = pd.read_csv(f"{V3}/by_source_runs.csv")
w = r.pivot_table(index=["embeddings", "seed"], columns="group", values="acc")
for n in BB:
    x = 100 * w.loc[f"{n}_padsq"]
    print(f"{n:14s} angler {ms(x.image_box)} web {ms(x.web_like)} same17 {ms(x.image_box_mixed)} | web-angler {(x.web_like - x.image_box).mean():+.1f} (min seed {(x.web_like - x.image_box).min():+.1f})")
a = r.pivot_table(index=["group", "seed"], columns="embeddings", values="acc")
for g in ("image_box", "web_like", "image_box_mixed"):
    d = 100 * (a.loc[g].bioclip2_padsq - a.loc[g].clip_vith14_padsq)
    print(f"BioCLIP2-CLIP {g}: {ms(d)}")
print("n_test per seed", r[r.embeddings == "clip_vith14_padsq"].groupby("group").n_test.agg(["min", "max"]).to_dict("index"))

print("\n== duplicate sensitivity (5 seeds) ==")
print(open("results/dupsens/summary.csv", encoding="utf-8").read())
print(open("results/dupsens/delta_none_to_T090.csv", encoding="utf-8").read())
print(open("results/dupsens/clip_grouping_check.csv", encoding="utf-8").read())
for n in BB:
    base, _ = acc(f"{n}_padsq", d="results")
    ch = []
    for t in ("T097", "T095", "T093", "T091", "T090"):
        x, _ = acc(f"{n}_padsq_{t}", d="results/dupsens")
        ch.append(x.mean() - base.mean())
    print(f"{n:14s} max |change in mean| vs v2: {max(abs(v) for v in ch):.1f} ({', '.join(f'{v:+.1f}' for v in ch)})")
