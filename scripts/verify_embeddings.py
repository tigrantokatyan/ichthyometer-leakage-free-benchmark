"""Compare the 8 embedding files with the published hashes in embeddings/expected_hashes.csv.

The hash is the SHA-256 of the raw float32 array bytes (hashlib.sha256(X.tobytes())), not of the .npy file.
An exact match is expected only in the extraction environment described in the README. Elsewhere the
last bits of the floats may differ, and the tolerant check in the README applies.

Usage: python scripts/verify_embeddings.py
"""
import csv
import hashlib
import pathlib
import sys

import numpy as np

n_ok = 0
rows = list(csv.DictReader(open("embeddings/expected_hashes.csv", encoding="utf-8")))
for r in rows:
    path = pathlib.Path("embeddings") / f"{r['name']}.npy"
    if not path.is_file():
        print(f"MISSING   {r['name']}")
        continue
    X = np.load(path)
    shape = "x".join(map(str, X.shape))
    digest = hashlib.sha256(X.tobytes()).hexdigest()
    ok = X.dtype == np.float32 and shape == r["shape"] and digest == r["sha256"]
    n_ok += ok
    print(f"{'OK' if ok else 'DIFFERENT':9s} {r['name']:20s} {shape:9s} {X.dtype}  {digest}")
print(f"{n_ok}/{len(rows)} embeddings match the published hashes")
sys.exit(0 if n_ok == len(rows) else 1)
