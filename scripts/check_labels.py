import csv, hashlib, pathlib, collections, re

root = pathlib.Path("dataset")
print("== filename species != folder ==")
for f in sorted(root.rglob("*")):
    if not f.is_file():
        continue
    m = re.match(r"(.+?)_image_\d+_box\d+", f.name)
    if m and m.group(1).lower() != f.parent.name.lower():
        print(f"  folder={f.parent.name!r:28} file={f.name}")

print("\n== byte-identical files ==")
hashes = collections.defaultdict(list)
for f in root.rglob("*"):
    if f.is_file():
        hashes[hashlib.sha256(f.read_bytes()).hexdigest()].append(f"{f.parent.name}/{f.name}")
dups = [v for v in hashes.values() if len(v) > 1]
for v in dups:
    print("  ", v)
print("duplicate groups:", len(dups))

print("\n== grouped split sizes per class (min/max over classes and seeds) ==")
rows = list(csv.DictReader(open("data/splits.csv", encoding="utf-8")))
cnt = collections.Counter((r["seed"], r["species"], r["grouped"]) for r in rows)
for s in ("train", "val", "test"):
    vals = [c for (seed, sp, sp_split), c in cnt.items() if sp_split == s]
    print(f"  {s}: min={min(vals)} max={max(vals)}")