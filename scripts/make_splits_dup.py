"""Photo-grouped splits with near-duplicate groups (sensitivity analysis).

Usage: python scripts/make_splits_dup.py [groups file, default dup_groups.csv]

Same procedure as make_splits.py (5 seeds, 12/4/8 per class, data_fixes.csv applied, same random
stream), except that the grouping key is a group_T* column of dup_groups.csv instead of photo_key.
Writes splits_T097.csv ... splits_T090.csv, and splits_v3.csv (= splits_T097.csv, the canonical splits
since 20 Nov 2026: photo groups plus the 8 same-picture pairs). splits.csv (T = none, splits v2) is left
unchanged as the "before" reference. This script checks that plain photo_key reproduces it exactly.
Another groups file (e.g. dup_groups_clip.csv) writes splits_T090clip.csv etc. and no splits_v3.csv.
"""
import sys, csv, random, collections
import pandas as pd

SEEDS = range(5)
N_TEST, N_VAL = 8, 4
GROUPS = sys.argv[1] if len(sys.argv) > 1 else "dup_groups.csv"
SUFFIX = GROUPS.removeprefix("dup_groups").removesuffix(".csv").lstrip("_")  # "" or e.g. "clip"
V3_TAG = "T097"

rows = list(csv.DictReader(open("data/dataset_manifest.csv", encoding="utf-8")))
fixes = {(r["folder"], r["filename"]) for r in csv.DictReader(open("data/data_fixes.csv", encoding="utf-8")) if r["action"] == "exclude"}
rows = [r for r in rows if (r["species"], r["filename"]) not in fixes]
groups_file = {(r["species"], r["filename"]): r for r in csv.DictReader(open(f"data/{GROUPS}", encoding="utf-8"))}
TAGS = [c.removeprefix("group_") for c in next(iter(groups_file.values())) if c.startswith("group_")]


def make(key_of):
    by_sp = collections.defaultdict(list)
    for r in rows:
        by_sp[r["species"]].append(r)
    out, report = [], []
    for seed in SEEDS:
        rng = random.Random(seed)
        for sp in sorted(by_sp):
            files = sorted(by_sp[sp], key=lambda r: r["filename"])
            order = files[:]
            rng.shuffle(order)  # naive split: consumes the random stream exactly as make_splits.py
            naive = {r["filename"]: ("test" if i < N_TEST else "val" if i < N_TEST + N_VAL else "train")
                     for i, r in enumerate(order)}
            groups = collections.defaultdict(list)
            for r in files:
                groups[key_of(r)].append(r["filename"])
            keys = sorted(groups)
            rng.shuffle(keys)
            grouped, n = {}, {"test": 0, "val": 0}
            for k in keys:
                size = len(groups[k])
                if n["test"] + size <= N_TEST:
                    s = "test"
                elif n["val"] + size <= N_VAL:
                    s = "val"
                else:
                    s = "train"
                if s in n:
                    n[s] += size
                for f in groups[k]:
                    grouped[f] = s
            n_train = sum(v == "train" for v in grouped.values())
            report.append(dict(seed=seed, species=sp, n_test=n["test"], n_val=n["val"], n_train=n_train,
                               largest_group=max(len(g) for g in groups.values())))
            for r in files:
                out.append(dict(seed=seed, species=sp, filename=r["filename"], photo_key=r["photo_key"],
                                scheme=r["scheme"], naive=naive[r["filename"]], grouped=grouped[r["filename"]],
                                group_key=key_of(r)))
    return pd.DataFrame(out), pd.DataFrame(report)


ref, _ = make(lambda r: r["photo_key"])
old = pd.read_csv("data/splits.csv")
assert ref.drop(columns="group_key").equals(old), "T=none does not reproduce splits.csv"
print("T=none reproduces splits.csv exactly")

short = []
for t in TAGS:
    df, rep = make(lambda r: groups_file[(r["species"], r["filename"])][f"group_{t}"])
    df.to_csv(f"data/splits_{t}{SUFFIX}.csv", index=False)
    if not SUFFIX and t == V3_TAG:
        df.to_csv("data/splits_v3.csv", index=False)
    bad = rep[rep.n_test < N_TEST]
    short.append(dict(T=t + SUFFIX, classes_short_of_8_test=bad.species.nunique(), class_seed_cases=len(bad),
                      min_test=rep.n_test.min(), min_val=rep.n_val.min(), min_train=rep.n_train.min(),
                      largest_group=rep.largest_group.max()))
    if len(bad):
        print(f"{t}: classes with < 8 test images:",
              ", ".join(f"{r.species} seed {r.seed} ({r.n_test} test)" for r in bad.itertuples()))
    rep.to_csv(f"results/dupsens/split_sizes_{t}{SUFFIX}.csv", index=False)
print(pd.DataFrame(short).to_string(index=False))
pd.DataFrame(short).to_csv(f"results/dupsens/split_fill{SUFFIX and '_' + SUFFIX}.csv", index=False)
