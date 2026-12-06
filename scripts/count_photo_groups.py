r"""Photo-group counts on the 909 crops used (data_fixes.csv applied), before and after the v3 merge.

Usage: python scripts/count_photo_groups.py

"before" = photo_key from dataset_manifest.csv (image number for angler crops; a file-name heuristic
for the other files). "v3" = group_T097 from dup_groups.csv (photo_key groups plus the 8 same-picture pairs).
Also re-checks SSIM / dHash for the 8 same-picture pairs with the functions of imgsim.py.
"""
import json
import numpy as np, pandas as pd

man = pd.read_csv("data/dataset_manifest.csv")
fixes = pd.read_csv("data/data_fixes.csv")
excluded = {(r.folder, r.filename) for r in fixes.itertuples() if r.action == "exclude"}
keep = [(s, f) not in excluded for s, f in zip(man.species, man.filename)]
groups = pd.read_csv("data/dup_groups.csv")
d = man[keep].merge(groups[["species", "filename", "group_T097"]], on=["species", "filename"], how="left")
assert len(d) == 909 and d.group_T097.notna().all()

out = {}
for label, key in (("before (photo_key)", "photo_key"), ("v3 (photo_key + 8 same-picture pairs)", "group_T097")):
    g = d.groupby(["species", key]).size()
    multi = g[g > 1]
    out[label] = dict(crops=int(g.sum()), groups=int(len(g)), groups_with_2plus=int(len(multi)),
                      crops_in_those=int(multi.sum()), min_size=int(multi.min()), max_size=int(multi.max()))
    print(f"{label}: {out[label]}")

# SSIM / dHash for the 8 same-picture pairs (edges with DINOv2 cosine >= 0.97 not already sharing a photo_key)
ns = {}
exec(open("scripts/imgsim.py", encoding="utf-8").read().split("idx = pd.read_csv")[0], ns)
e = pd.read_csv("results/dup_edges.csv")
e = e[(e.cos >= 0.97) & ~e.same_photo_key]
assert len(e) == 8
rows = []
for r in e.itertuples():
    a, b = f"dataset/{r.species}/{r.file_a}", f"dataset/{r.species}/{r.file_b}"
    ga, gb = ns["grey"](a), ns["grey"](b)
    s = max(ns["ssim"](ga, gb), ns["ssim"](ga, gb[:, ::-1]))
    h = min(int((ns["dhash"](a) != ns["dhash"](b)).sum()), int((ns["dhash"](a) != ns["dhash"](b, flip=True)).sum()))
    rows.append(dict(species=r.species, file_a=r.file_a, file_b=r.file_b, cos_dinov2=round(r.cos, 4), ssim=round(s, 3), dhash_bits=h))
pairs = pd.DataFrame(rows)
print(pairs.to_string(index=False))
print(f"8 pairs: SSIM {pairs.ssim.min():.3f}-{pairs.ssim.max():.3f}, dHash {pairs.dhash_bits.min()}-{pairs.dhash_bits.max()} bits")
pairs.to_csv("results/same_picture_pairs.csv", index=False)
json.dump(out, open("results/photo_group_counts.json", "w"), indent=2)
