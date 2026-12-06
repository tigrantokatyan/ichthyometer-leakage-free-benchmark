"""Near-duplicate photo groups for the sensitivity analysis (does not touch dataset/).

Usage: python scripts/dup_groups.py

Rule: for each threshold T, every same-species pair of images (data_fixes.csv exclusions removed)
whose DINOv2 ViT-L/14 padsq cosine is >= T is put in one photo group, together with the existing
photo_key groups. Groups are merged transitively (A~B and B~C -> one group of A, B, C).
Outputs:
  dup_groups.csv              species, filename, photo_key, group_T097 ... group_T090
  results/dup_edges.csv       every same-species pair with cosine >= the loosest threshold
  results/dup_clusters.txt    connected clusters of those pairs (which image links to which)
"""
import sys, json, hashlib, collections
import numpy as np, pandas as pd

EMB = sys.argv[1] if len(sys.argv) > 1 else "dinov2_vitl14_padsq"
THRESHOLDS = tuple(float(t) for t in sys.argv[2:]) or (0.97, 0.95, 0.93, 0.91, 0.90)
SUFFIX = "" if EMB == "dinov2_vitl14_padsq" else "_" + EMB.split("_")[0]
# clusters the researchers spotted by eye (sanity check only)
SEEN = {"A (pairs 01, 23, 24, 30)": [("Scomber scombrus", f) for f in (
            "438011688_original_segmented.jpg", "originherhal_box0.png", "lagregrrge_box0.png", "laerhehrge_box0.png")],
        "B (pairs 09, 10, 15)": [("Loligo vulgaris", f"Loligo vulgaris_image_{n}.png") for n in (
            "718_box0", "650_box4", "1028_box7", "352_box8")]}


def tag(t):  # 0.97 -> T097, 0.935 -> T0935
    s = f"{t:.2f}" if abs(t * 100 - round(t * 100)) < 1e-9 else f"{t:.3f}"
    return "T0" + s[2:]


man = pd.read_csv("data/dataset_manifest.csv")
fixes = pd.read_csv("data/data_fixes.csv")
excluded = {(r.folder, r.filename) for r in fixes.itertuples() if r.action == "exclude"}
keep = np.array([(s, f) not in excluded for s, f in zip(man.species, man.filename)])
X = np.load(f"embeddings/{EMB}.npy")
assert hashlib.sha256(X.tobytes()).hexdigest() == json.load(open(f"embeddings/{EMB}.json"))["embeddings_sha256"]
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
S = Xn @ Xn.T

sp = man.species.to_numpy()
i, j = np.triu_indices(len(man), 1)
m = (sp[i] == sp[j]) & keep[i] & keep[j] & (S[i, j] >= min(THRESHOLDS))
edges = pd.DataFrame(dict(i=i[m], j=j[m], cos=S[i[m], j[m]]))
edges["species"] = sp[edges.i]
edges["file_a"], edges["file_b"] = man.filename[edges.i].values, man.filename[edges.j].values
edges["scheme_a"], edges["scheme_b"] = man.scheme[edges.i].values, man.scheme[edges.j].values
edges["same_photo_key"] = man.photo_key[edges.i].values == man.photo_key[edges.j].values
edges = edges.sort_values("cos", ascending=False).reset_index(drop=True)


def components(n, pairs):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in pairs:
        parent[find(a)] = find(b)
    return [find(a) for a in range(n)]


# photo_key groups are always kept (crops of one photograph), near-duplicate edges are added on top
key_pairs = [(a, b) for idx in man.groupby(["species", "photo_key"]).indices.values() for a, b in zip(idx[:-1], idx[1:])]
out = man[["species", "filename", "photo_key"]].copy()
out["excluded"] = ~keep
row = {(s, f): k for k, (s, f) in enumerate(zip(man.species, man.filename))}
lines, summary = [], []
for t in THRESHOLDS:
    e = edges[edges.cos >= t]
    root = components(len(man), key_pairs + list(zip(e.i, e.j)))
    # group label: the smallest photo_key in the group, so labels are stable and readable
    label = {}
    for k, r in enumerate(root):
        label[r] = min(label.get(r, man.photo_key[k]), man.photo_key[k])
    out[f"group_{tag(t)}"] = [label[r] for r in root]
    new = e[~e.same_photo_key]
    imgs = set(new.i) | set(new.j)
    summary.append(dict(T=t, pairs=len(e), pairs_new=len(new), images_linked=len(imgs)))
    seen = []
    for name, files in SEEN.items():
        g = {out[f"group_{tag(t)}"][row[f]] for f in files}
        seen.append(f"{name}: {'one group' if len(g) == 1 else f'{len(g)} groups'}")
    lines.append(f"T={t}: {len(e)} pairs >= T ({len(new)} not already sharing a photo_key), "
                 f"{len(imgs)} images linked | " + ", ".join(seen))

out.to_csv(f"data/dup_groups{SUFFIX}.csv", index=False)
edges.drop(columns=["i", "j"]).to_csv(f"results/dup_edges{SUFFIX}.csv", index=False)

# clusters of the loosest threshold, listing every edge and the strictest T at which it appears
new = edges[~edges.same_photo_key]
root = components(len(man), list(zip(new.i, new.j)))
clusters = collections.defaultdict(list)
for e in new.itertuples():
    clusters[root[e.i]].append(e)
report = [f"Near-duplicate clusters ({EMB} cosine >= {min(THRESHOLDS)}, same species, "
          f"pairs already sharing a photo_key left out). {len(clusters)} clusters.", ""]
for n, (r, es) in enumerate(sorted(clusters.items(), key=lambda kv: -max(e.cos for e in kv[1])), 1):
    members = sorted({e.file_a for e in es} | {e.file_b for e in es})
    report.append(f"cluster {n}: {es[0].species}, {len(members)} images, strongest link {max(e.cos for e in es):.4f}")
    for f in members:
        report.append(f"    {f}  ({man.scheme[row[(es[0].species, f)]]}, photo_key {man.photo_key[row[(es[0].species, f)]]})")
    for e in sorted(es, key=lambda e: -e.cos):
        report.append(f"    link {e.cos:.4f}  {e.file_a}  <->  {e.file_b}")
    report.append("")
open(f"results/dup_clusters{SUFFIX}.txt", "w", encoding="utf-8").write("\n".join(report))

print("\n".join(lines))
print(f"\n{len(clusters)} clusters at T={min(THRESHOLDS)}, sizes: "
      f"{dict(sorted(collections.Counter(len({e.file_a for e in es} | {e.file_b for e in es}) for es in clusters.values()).items()))}")
pd.DataFrame(summary).to_csv(f"results/dup_groups_summary{SUFFIX}.csv", index=False)
print(f"wrote data/dup_groups{SUFFIX}.csv, results/dup_edges{SUFFIX}.csv, results/dup_clusters{SUFFIX}.txt")
