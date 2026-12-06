import csv, collections, pathlib, re

root = pathlib.Path("dataset")
rows = []
for f in sorted(root.rglob("*")):
    if not f.is_file():
        continue
    sp, n = f.parent.name, f.name
    m = re.search(r"_image_(\d+)_box\d+", n)
    if m:
        scheme, key = "image_box", "image_" + m.group(1)  # assumed shared across species
    elif "_original_segmented" in n:
        scheme, key = "original_segmented", sp + "|" + n
    elif ".rf." in n:
        scheme, key = "roboflow_like", sp + "|" + n.split(".rf.")[0]
    elif re.search(r"_box\d+\.png$", n):
        scheme, key = "other_box", sp + "|" + re.sub(r"_box\d+\.png$", "", n)
    else:
        scheme, key = "other", sp + "|" + n
    rows.append(dict(species=sp, filename=n, ext=f.suffix.lower(), scheme=scheme, photo_key=key))

with open("data/dataset_manifest.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("files:", len(rows))
print("by scheme:", dict(collections.Counter(r["scheme"] for r in rows)))
per_sp = collections.defaultdict(collections.Counter)
key_species = collections.defaultdict(set)
for r in rows:
    per_sp[r["species"]][r["photo_key"]] += 1
    key_species[r["photo_key"]].add(r["species"])
dups = [(sp, k, c) for sp in per_sp for k, c in per_sp[sp].items() if c > 1]
print("same-species same-photo groups:", len(dups), "covering", sum(c for _, _, c in dups), "crops")
print("photo keys spanning >1 species:", sum(len(s) > 1 for s in key_species.values()))
print("distinct photo keys per species (of 24 files):")
for sp in sorted(per_sp):
    print(f"  {sp}: {len(per_sp[sp])}")