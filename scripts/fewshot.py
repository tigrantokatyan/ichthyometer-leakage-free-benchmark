"""Few-shot / unknown-species experiment (scope item 4).

Usage: python scripts/fewshot.py <embedding name> [splits file, default splits_v3.csv]

For each split seed (5) x hold-out partition (10):
  - hold out 10 species (never the mixed-name classes), the other 28 are "known"
  - known prototypes = mean of each known class's grouped TRAIN images
  - AUROC: score = max cosine to known prototypes, positives = known-class grouped
    TEST images, negatives = held-out-class grouped TEST images. Reported with all
    held-out negatives and with held-out cephalopod test images removed.
  - few-shot: add each held-out species as a prototype from k images of its grouped
    TRAIN split (k = 1, 5: several random draws, k = "all": every train image, one run),
    then 38-way nearest-prototype classification of the whole grouped TEST split.
Nothing is tuned and val is not used.
"""
import sys, json, hashlib, subprocess, datetime, pathlib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

NAME = sys.argv[1]
N_HELDOUT, N_PARTITIONS, N_DRAWS, SHOTS = 10, 10, 5, (1, 5)
# classes containing files named after another species. Serranus cabrilla: 1 file named Serranus scriba
# (image_103_box4, same photo as Serranus scriba image_103_box6).
MIXED_NAME = {"Labrus merula", "Spicara maena", "Pagellus erythrinus", "Serranus cabrilla"}
CEPHALOPODS = {"Loligo vulgaris", "Octopus vulgaris", "Sepia officinalis"}

X = np.load(f"embeddings/{NAME}.npy")
meta = json.load(open(f"embeddings/{NAME}.json"))
assert hashlib.sha256(X.tobytes()).hexdigest() == meta["embeddings_sha256"], "embedding file changed"
man = pd.read_csv("data/dataset_manifest.csv")
assert len(man) == X.shape[0] == 912
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
row = {(s, f): i for i, (s, f) in enumerate(zip(man.species, man.filename))}
classes = sorted(man.species.unique())
cidx = {c: k for k, c in enumerate(classes)}
SPLITS = sys.argv[2] if len(sys.argv) > 2 else "splits_v3.csv"  # canonical splits (splits.csv = v2 reference)
OUT, TAG = {"splits_v3.csv": ("results/v3", ""), "splits.csv": ("results", "")}.get(
    SPLITS, ("results/dupsens", "_" + pathlib.Path(SPLITS).stem.removeprefix("splits_")))
splits = pd.read_csv(f"data/{SPLITS}")
assert MIXED_NAME | CEPHALOPODS <= set(classes)

eligible = [c for c in classes if c not in MIXED_NAME]  # 34 classes
PARTITION_SEED = 0


def balanced_partitions(species, n_parts, size, seed):
    """Random partitions where every species is held out equally often (100 slots / 34 species:
    32 species 3 times, 2 species 2 times, which ones is random) and never twice in one partition.
    Rejection sampling: shuffle the 100 slots, cut into 10 blocks, retry until no block repeats a species."""
    rng = np.random.default_rng(seed)
    slots = n_parts * size
    base, extra = divmod(slots, len(species))
    order = rng.permutation(len(species))
    counts = np.full(len(species), base)
    counts[order[:extra]] += 1
    pool = np.repeat(np.arange(len(species)), counts)
    for attempt in range(1, 1_000_000):
        blocks = rng.permutation(pool).reshape(n_parts, size)
        if all(len(set(b)) == size for b in blocks):
            parts = [sorted(species[i] for i in b) for b in blocks]
            assert len({tuple(p) for p in parts}) == n_parts
            return parts, attempt
    raise RuntimeError("no valid partition set found")


partitions, n_attempts = balanced_partitions(eligible, N_PARTITIONS, N_HELDOUT, PARTITION_SEED)
times_held = {c: sum(c in p for p in partitions) for c in eligible}
assert set(times_held.values()) <= {2, 3}

def proto(idx):
    p = Xn[idx].mean(0)
    return p / np.linalg.norm(p)

runs = []
for seed, df in splits.groupby("seed"):
    seed = int(seed)
    tr, te = df[df.grouped == "train"], df[df.grouped == "test"]
    train_idx = {c: np.array([row[(c, f)] for f in g.filename]) for c, g in tr.groupby("species")}
    ite = np.array([row[k] for k in zip(te.species, te.filename)])
    yte = np.array([cidx[s] for s in te.species])
    S_test = Xn[ite]
    full = np.stack([proto(train_idx[c]) for c in classes])  # every class from all its train images

    for p, held in enumerate(partitions):
        held_k = np.array([cidx[c] for c in held])
        is_new = np.isin(yte, held_k)
        known_k = np.array([k for k in range(len(classes)) if k not in set(held_k)])

        # (a) unknown detection with the 28 known prototypes
        score = (S_test @ full[known_k].T).max(1)
        is_ceph = np.isin(yte, [cidx[c] for c in CEPHALOPODS])
        keep = ~(is_new & is_ceph)
        auroc_all = roc_auc_score(~is_new, score)
        auroc_noceph = roc_auc_score(~is_new[keep], score[keep])
        n_ceph = len(set(held) & CEPHALOPODS)

        # (b) add held-out species as new prototypes, 38-way classification
        def evaluate(P, k, draw):
            pred = (S_test @ P.T).argmax(1)
            ok = pred == yte
            runs.append(dict(seed=seed, partition=p, k=k, draw=draw,
                             n_ceph_heldout=n_ceph, auroc_all=auroc_all, auroc_noceph=auroc_noceph,
                             acc_new=ok[is_new].mean(), acc_old=ok[~is_new].mean(), acc_overall=ok.mean()))
            return ok.mean()

        overall_full = evaluate(full, "all", 0)
        for k in SHOTS:
            for d in range(N_DRAWS):
                rng = np.random.default_rng([seed, p, k, d])
                P = full.copy()
                for c in held:
                    P[cidx[c]] = proto(rng.choice(train_idx[c], k, replace=False))
                evaluate(P, str(k), d)

    # sanity check: k="all" is exactly the 38-way baseline of baseline.py
    base_acc = (S_test @ full.T).argmax(1) == yte
    assert np.isclose(overall_full, base_acc.mean())

res = pd.DataFrame(runs)
metrics = ["auroc_all", "auroc_noceph", "acc_new", "acc_old", "acc_overall"]
# one unit = (seed, partition). Shot draws are averaged inside a unit first
units = res.groupby(["k", "seed", "partition"])[metrics].mean().reset_index()
summary = units.groupby("k")[metrics].agg(["mean", "std"])
summary = summary.reindex(["1", "5", "all"])
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary.insert(0, "n_units", units.groupby("k").size())

pd.set_option("display.width", 200)
print("embeddings:", NAME)
print(f"held-out partitions (balanced, seed {PARTITION_SEED}, found after {n_attempts} draws):")
for p, h in enumerate(partitions):
    print(f"  {p}: {', '.join(h)}")
print("times held out:", {n: sum(v == n for v in times_held.values()) for n in (2, 3)},
      "| cephalopods:", {c: times_held[c] for c in sorted(CEPHALOPODS)})
print("\nmean / std over 50 (seed x partition) units:")
print(summary.round(4).to_string())

pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)
res.to_csv(f"{OUT}/fewshot_{NAME}{TAG}_runs.csv", index=False)
summary.to_csv(f"{OUT}/fewshot_{NAME}{TAG}_summary.csv")
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump(dict(method="frozen embeddings, nearest prototype, 10 held-out species, 28 known. "
                      "AUROC of max cosine to known prototypes. Held-out added as prototypes from k grouped-train images",
               embeddings=NAME, splits=SPLITS, embeddings_sha256=meta["embeddings_sha256"],
               n_heldout=N_HELDOUT, n_partitions=N_PARTITIONS, n_draws=N_DRAWS, shots=list(SHOTS) + ["all"],
               excluded_from_holdout=sorted(MIXED_NAME), cephalopods=sorted(CEPHALOPODS),
               partition_design=f"balanced: each of {len(eligible)} eligible species held out 2 or 3 times, never twice in "
                                "one partition. Same partitions for every split seed and backbone",
               partition_seed=PARTITION_SEED, partitions=partitions, times_held_out=times_held,
               std_over="50 units = 5 split seeds x 10 partitions (draws averaged within a unit)",
               git_commit=commit, date=datetime.datetime.now().isoformat()),
          open(f"{OUT}/fewshot_{NAME}{TAG}.json", "w"), indent=2)
