r"""splits v3 without Trachinus araneus (37 classes), for comparison with the base paper's Fig. 3.

Usage: python scripts/make_splits_v3_37cls.py

The base paper's reported confusion matrix (Fig. 3, p. 634) contains 37 classes; T. araneus, present in
the release, does not appear. This file is splits_v3.csv with every T. araneus row removed; all other
assignments are unchanged (8 test images per class, 296 per seed).
"""
import pandas as pd

s = pd.read_csv("data/splits_v3.csv")
out = s[s.species != "Trachinus araneus"]
assert out.species.nunique() == 37 and len(s) - len(out) == 24 * 5
assert (out[out.grouped == "test"].groupby("seed").size() == 296).all()
out.to_csv("data/splits_v3_37cls.csv", index=False)
print("wrote splits_v3_37cls.csv:", len(out), "rows, 37 classes, 296 test images per seed")
