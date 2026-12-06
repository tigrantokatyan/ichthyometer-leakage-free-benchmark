"""Summary table of the near-duplicate sensitivity analysis.

Usage: python scripts/dup_sensitivity.py
Needs: dup_groups.py, make_splits_dup.py, then baseline.py and fewshot.py run with every splits_T*.csv.
Reads results/ (T = none, the reference) and results/dupsens/ (T097 ... T090).
"""
import pandas as pd

NAMES = {"clip_vith14_padsq": "CLIP", "bioclip_padsq": "BioCLIP", "bioclip2_padsq": "BioCLIP 2",
         "dinov2_vitl14_padsq": "DINOv2"}
TS = [("none", ""), ("0.97", "_T097"), ("0.95", "_T095"), ("0.93", "_T093"), ("0.91", "_T091"), ("0.90", "_T090")]
groups = pd.read_csv("results/dup_groups_summary.csv")
groups["T"] = groups["T"].map(lambda t: f"{t:.2f}")


def path(kind, name, tag):
    return f"results/{kind}_{name}.csv" if not tag else f"results/dupsens/{kind}_{name}{tag}.csv"


rows, per_seed = [], []
for t, tag in TS:
    g = groups[groups["T"] == t]
    r = dict(T=t, pairs_grouped=int(g.pairs_new.iloc[0]) if len(g) else 0,
             images_linked=int(g.images_linked.iloc[0]) if len(g) else 0)
    for name, short in NAMES.items():
        b = pd.read_csv(path("baseline", name, tag))
        b = b[b.split == "grouped"].set_index("seed")
        f = pd.read_csv(path("fewshot", name, tag).replace(".csv", "_runs.csv"))
        units = f.groupby(["k", "seed", "partition"])[["acc_new", "auroc_all"]].mean().reset_index()
        new5 = units[units.k.astype(str) == "5"].groupby("seed").acc_new.mean()
        auroc = units[units.k.astype(str) == "all"].groupby("seed").auroc_all.mean()
        u5 = units[units.k.astype(str) == "5"].acc_new
        ua = units[units.k.astype(str) == "all"].auroc_all
        r[f"{short} acc"] = 100 * b.acc.mean(), 100 * b.acc.std()
        r[f"{short} 5-shot new"] = 100 * u5.mean(), 100 * u5.std()
        r[f"{short} AUROC"] = ua.mean(), ua.std()
        r[f"{short} n_test"] = f"{b.n_test.min()}-{b.n_test.max()}"
        for seed in b.index:
            per_seed.append(dict(T=t, backbone=short, seed=seed, acc=b.acc[seed], new5=new5[seed], auroc=auroc[seed]))
    rows.append(r)

tab = pd.DataFrame(rows).set_index("T")
flat = tab.copy()
for c in tab.columns:
    if isinstance(tab[c].iloc[0], tuple):
        nd = 3 if "AUROC" in c else 1
        flat[c] = tab[c].map(lambda v: f"{v[0]:.{nd}f} ± {v[1]:.{nd}f}")
flat.to_csv("results/dupsens/summary.csv")

# change from T = none to the strictest grouping (0.90), paired by seed
ps = pd.DataFrame(per_seed)
delta = []
for short in NAMES.values():
    a = ps[(ps["T"] == "none") & (ps.backbone == short)].set_index("seed")
    z = ps[(ps["T"] == "0.90") & (ps.backbone == short)].set_index("seed")
    d = z[["acc", "new5", "auroc"]] - a[["acc", "new5", "auroc"]]
    delta.append({"backbone": short,
                  "acc (points)": f"{100 * d.acc.mean():+.1f} ± {100 * d.acc.std():.1f}",
                  "5-shot new (points)": f"{100 * d.new5.mean():+.1f} ± {100 * d.new5.std():.1f}",
                  "AUROC": f"{d.auroc.mean():+.3f} ± {d.auroc.std():.3f}"})
delta = pd.DataFrame(delta)
delta.to_csv("results/dupsens/delta_none_to_T090.csv", index=False)

pd.set_option("display.width", 250)
cols = ["pairs_grouped", "images_linked"] + [c for c in flat.columns if c.endswith(("acc", "new", "AUROC"))]
for short in NAMES.values():
    pass
print(flat[["pairs_grouped", "images_linked"]].to_string(), "\n")
for metric in ("acc", "5-shot new", "AUROC"):
    print(f"{metric}:")
    print(flat[[f"{s} {metric}" for s in NAMES.values()]].to_string(), "\n")
print("change T = none -> T = 0.90 (paired by seed, mean ± std over 5 seeds):")
print(delta.to_string(index=False))
