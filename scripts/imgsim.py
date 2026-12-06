"""Image-level similarity for the 30 near-duplicate candidate pairs (objective check, no embeddings).

Usage: python scripts/imgsim.py

For each pair in results/neardup_pairs/index.csv: both crops are padded to square (same pad_to_square as
the embeddings), converted to greyscale and resized to 128x128, then
  ssim      : structural similarity (Gaussian window, sigma 1.5), best of original / horizontally flipped B
  dhash_bits: Hamming distance of 64-bit difference hashes (0 = identical), best of the two orientations
plus file sizes, pixel sizes and photo ids from the file names. The pairs the researchers grouped by eye
(cluster A: pairs 01, 23, 24, 30, cluster B: 09, 10, 15) are marked.
"""
import re, pathlib
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

SEEN = {1: "A", 23: "A", 24: "A", 30: "A", 9: "B", 10: "B", 15: "B"}


def pad_to_square(img):  # same as extract_embeddings_colab.py
    a = np.asarray(img)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    fill = tuple(int(v) for v in np.median(border, axis=0))
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def grey(path, size=128):
    im = pad_to_square(Image.open(path).convert("RGB")).convert("L").resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.float64)


def ssim(x, y, L=255.0):
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mx, my = gaussian_filter(x, 1.5), gaussian_filter(y, 1.5)
    sxx = gaussian_filter(x * x, 1.5) - mx * mx
    syy = gaussian_filter(y * y, 1.5) - my * my
    sxy = gaussian_filter(x * y, 1.5) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return float(m.mean())


def dhash(path, flip=False):
    im = pad_to_square(Image.open(path).convert("RGB")).convert("L")
    if flip:
        im = ImageOps.mirror(im)
    a = np.asarray(im.resize((9, 8), Image.BICUBIC), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def photo_id(f):
    m = re.match(r"(\d{6,})_original_segmented", f) or re.search(r"_image_(\d+)_box", f)
    return m.group(1) if m else ""


idx = pd.read_csv("results/neardup_pairs/index.csv")
rows = []
for k, r in enumerate(idx.itertuples(), 1):
    a, b = pathlib.Path("dataset") / r.species / r.file_a, pathlib.Path("dataset") / r.species / r.file_b
    ga, gb = grey(a), grey(b)
    s_plain, s_flip = ssim(ga, gb), ssim(ga, gb[:, ::-1])
    h_plain = int((dhash(a) != dhash(b)).sum())
    h_flip = int((dhash(a) != dhash(b, flip=True)).sum())
    ia, ib = Image.open(a), Image.open(b)
    rows.append(dict(pair=f"{k:02d}", seen_cluster=SEEN.get(k, ""), species=r.species, pair_type=r.pair_type,
                     cos_dinov2=round(r.cos_dinov2_vitl14_padsq, 4), cos_clip=round(r.cos_clip_vith14_padsq, 4),
                     ssim=round(max(s_plain, s_flip), 3), ssim_flipped=s_flip > s_plain,
                     dhash_bits=min(h_plain, h_flip),
                     size_a=f"{ia.width}x{ia.height}", size_b=f"{ib.width}x{ib.height}",
                     kb_a=round(a.stat().st_size / 1024, 1), kb_b=round(b.stat().st_size / 1024, 1),
                     id_a=photo_id(r.file_a), id_b=photo_id(r.file_b), file_a=r.file_a, file_b=r.file_b))

res = pd.DataFrame(rows)
res.to_csv("results/neardup_imgsim.csv", index=False)
pd.set_option("display.width", 250)
print(res.drop(columns=["file_a", "file_b", "species"]).sort_values("ssim", ascending=False).to_string(index=False))
