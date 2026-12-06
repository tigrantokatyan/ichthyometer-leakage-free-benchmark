import csv, random, collections

SEEDS = range(5)
N_TEST, N_VAL = 8, 4

rows = list(csv.DictReader(open("data/dataset_manifest.csv", encoding="utf-8")))
fixes = {(r["folder"], r["filename"]) for r in csv.DictReader(open("data/data_fixes.csv", encoding="utf-8")) if r["action"] == "exclude"}
rows = [r for r in rows if (r["species"], r["filename"]) not in fixes]
by_sp = collections.defaultdict(list)
for r in rows:
    by_sp[r["species"]].append(r)

def leak(assign, files):
    train_keys = {r["photo_key"] for r in files if assign[r["filename"]] == "train"}
    return sum(1 for r in files if assign[r["filename"]] == "test" and r["photo_key"] in train_keys)

out = []
for seed in SEEDS:
    rng = random.Random(seed)
    naive_leak = grouped_leak = 0
    test_sizes = []
    for sp in sorted(by_sp):
        files = sorted(by_sp[sp], key=lambda r: r["filename"])
        # naive: shuffle images, ignore photos
        order = files[:]
        rng.shuffle(order)
        naive = {r["filename"]: ("test" if i < N_TEST else "val" if i < N_TEST + N_VAL else "train")
                 for i, r in enumerate(order)}
        # grouped: whole photos go to one split
        groups = collections.defaultdict(list)
        for r in files:
            groups[r["photo_key"]].append(r["filename"])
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
        naive_leak += leak(naive, files)
        grouped_leak += leak(grouped, files)
        test_sizes.append(n["test"])
        for r in files:
            out.append(dict(seed=seed, species=sp, filename=r["filename"], photo_key=r["photo_key"],
                            scheme=r["scheme"], naive=naive[r["filename"]], grouped=grouped[r["filename"]]))
    print(f"seed {seed}: test imgs sharing a photo with train  naive={naive_leak}  grouped={grouped_leak}"
          f" | grouped test size per class min={min(test_sizes)} max={max(test_sizes)}")

with open("data/splits.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("wrote splits.csv with", len(out), "rows")