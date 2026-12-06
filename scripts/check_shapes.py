import pathlib
from PIL import Image
rows = []
for f in pathlib.Path("dataset").rglob("*"):
    if f.is_file():
        w, h = Image.open(f).size
        rows.append((max(w, h) / min(w, h), f.parent.name, f.name, w, h))
rows.sort()
r = [x[0] for x in rows]
print("files:", len(r), "| exactly square:", sum(x == 1 for x in r))
for q in (0.25, 0.5, 0.75, 0.9):
    print(f"aspect ratio {int(q*100)}th percentile: {r[int(q*(len(r)-1))]:.2f}")
print("most elongated:")
for x in rows[-5:]:
    print(f"  {x[0]:.2f}  {x[1]}/{x[2]}  ({x[3]}x{x[4]})")