"""Extract frozen image embeddings on a Colab GPU (T4).

Runs, in order:
  1. clip     : OpenCLIP ViT-H-14 laion2b_s32b_b79k        -> clip_vith14_raw, clip_vith14_padsq
  2. bioclip  : hf-hub:imageomics/bioclip   (ViT-B/16)     -> bioclip_raw,  bioclip_padsq
  3. bioclip2 : hf-hub:imageomics/bioclip-2 (ViT-L/14)     -> bioclip2_raw, bioclip2_padsq
  4. dinov2   : facebook/dinov2-large (ViT-L/14)           -> dinov2_vitl14_raw, dinov2_vitl14_padsq

All 912 crops in data/dataset_manifest.csv order, float32, not normalised.
_raw   = the model's standard preprocessing.
_padsq = pad_to_square (median border colour) first. For the CLIP-family models the
         standard preprocessing then follows. For DINOv2 the padded square is resized
         straight to 224x224 (no 256->224 centre-crop) so the whole fish stays visible.
_padwhite = the same as _padsq, but padded with white (255, 255, 255). Only extracted
         when asked for with --variants. Bit-identical to _padsq on this dataset,
         because the median border colour of every crop is white.

Writes embeddings/<name>.npy and .json, and embeddings_out.zip with the same files for download.
Check the result with: python scripts/verify_embeddings.py

Usage (Colab, from the repository root):
  python scripts/extract_embeddings_colab.py [--data dataset] [--only clip ...] [--variants raw padsq padwhite]
"""
import argparse, datetime, hashlib, json, pathlib, platform, zipfile
import numpy as np, pandas as pd, torch
from PIL import Image
import PIL, open_clip, torchvision, transformers, huggingface_hub
from torchvision import transforms as T

EXPECTED_MANIFEST_SHA256 = "2003fba02e812470ed3796c9affb4e0381c339f55dcb53d3a1e23f8b06a749d1"
EXPECTED_DATASET_SHA256 = "3b2710fd7bf85c49bcf77cd42f62b3aa96f464ae8fffbcb3c1ef48b22d7f99c0"
BATCH = 32
OUT = pathlib.Path("embeddings")
MANIFEST = "data/dataset_manifest.csv"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


WHITE = (255, 255, 255)
PAD_TEXT = dict(padsq="pad to square with median border colour", padwhite="pad to square with white (255, 255, 255)")


def pad_to_square(img, fill=None):
    """fill=None: median colour of the crop's border pixels (padsq). Otherwise the given RGB colour."""
    if fill is None:
        a = np.asarray(img)
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        fill = tuple(int(v) for v in np.median(border, axis=0))
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_images(data_dir):
    man_bytes = open(MANIFEST, "rb").read()
    assert sha256(man_bytes) == EXPECTED_MANIFEST_SHA256, f"{MANIFEST} is not the published version"
    man = pd.read_csv(MANIFEST)
    assert len(man) == 912
    paths = [pathlib.Path(data_dir) / s / f for s, f in zip(man.species, man.filename)]
    missing = [str(p) for p in paths if not p.is_file()]
    assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
    h = hashlib.sha256()
    for p in paths:
        h.update(hashlib.sha256(p.read_bytes()).digest())
    assert h.hexdigest() == EXPECTED_DATASET_SHA256, "image files differ from upstream commit 08134e9"
    imgs = [Image.open(p).convert("RGB") for p in paths]
    print(f"loaded {len(imgs)} images, manifest and image hashes OK")
    return imgs


@torch.no_grad()
def embed(forward, tf, imgs, variant):
    fill = WHITE if variant == "padwhite" else None
    out = []
    for i in range(0, len(imgs), BATCH):
        batch = torch.stack([tf(im if variant == "raw" else pad_to_square(im, fill))
                             for im in imgs[i:i + BATCH]]).to("cuda")
        out.append(forward(batch).float().cpu().numpy())
    X = np.concatenate(out).astype(np.float32)
    assert X.shape[0] == 912 and np.isfinite(X).all()
    return X


def env():
    return dict(torch=torch.__version__, torchvision=torchvision.__version__, open_clip=open_clip.__version__,
                transformers=transformers.__version__, huggingface_hub=huggingface_hub.__version__,
                pillow=PIL.__version__, numpy=np.__version__, python=platform.python_version(),
                gpu=torch.cuda.get_device_name(0))


def save(name, X, meta):
    OUT.mkdir(exist_ok=True)
    np.save(OUT / f"{name}.npy", X)
    meta = dict(meta, **env(), dtype="float32", normalized=False, row_order="dataset_manifest.csv", rows=912,
                batch_size=BATCH, manifest_sha256=EXPECTED_MANIFEST_SHA256, dataset_sha256=EXPECTED_DATASET_SHA256,
                embeddings_sha256=sha256(X.tobytes()),
                date=datetime.datetime.now(datetime.timezone.utc).isoformat())
    json.dump(meta, open(OUT / f"{name}.json", "w"), indent=2)
    print(f"saved {name} {X.shape}")


def clip(imgs, variants):
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-H-14", pretrained="laion2b_s32b_b79k")
    model = model.to("cuda").eval()
    for variant in variants:
        X = embed(model.encode_image, preprocess, imgs, variant)
        save(f"clip_vith14_{variant}", X, dict(
            model="ViT-H-14", pretrained="laion2b_s32b_b79k",
            loader="open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k'), preprocess",
            embedding_output="model.encode_image(batch).float()",
            preprocessing=(f"{PAD_TEXT[variant]}, then open_clip preprocess" if variant != "raw"
                           else "open_clip preprocess"),
            transform=repr(preprocess)))


def bioclip(imgs, repo, prefix, arch, variants):
    model, _, preprocess_val = open_clip.create_model_and_transforms(f"hf-hub:{repo}")
    model = model.to("cuda").eval()
    rev = huggingface_hub.HfApi().model_info(repo).sha
    for variant in variants:
        X = embed(model.encode_image, preprocess_val, imgs, variant)
        save(f"{prefix}_{variant}", X, dict(
            model=arch, weights=f"hf-hub:{repo}", hf_revision=rev,
            loader=f"open_clip.create_model_and_transforms('hf-hub:{repo}'), preprocess_val",
            embedding_output="model.encode_image(batch).float()",
            preprocessing=(f"{PAD_TEXT[variant]}, then open_clip preprocess_val" if variant != "raw"
                           else "open_clip preprocess_val"),
            transform=repr(preprocess_val)))


def dinov2(imgs, variants):
    repo = "facebook/dinov2-large"
    rev = huggingface_hub.HfApi().model_info(repo).sha  # pin the exact weights revision we load
    model = transformers.AutoModel.from_pretrained(repo, revision=rev).to("cuda").eval()
    # official DINOv2 eval transform (dinov2/data/transforms.py: make_classification_eval_transform)
    tf_raw = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    # padded square resized straight to 224x224, nothing cropped
    tf_pad = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def cls(batch):  # CLS token after the final LayerNorm
        return model(pixel_values=batch).last_hidden_state[:, 0]

    # cross-check our raw transform against the HF image processor on 16 images
    proc = transformers.AutoImageProcessor.from_pretrained(repo, revision=rev)
    with torch.no_grad():
        a = torch.stack([tf_raw(im) for im in imgs[:16]])
        b = proc(images=imgs[:16], return_tensors="pt").pixel_values
        ea, eb = cls(a.cuda()), cls(b.cuda())
        out = model(pixel_values=a.cuda())
    check = dict(max_abs_pixel_diff_vs_hf_processor=float((a - b).abs().max()),
                 min_cosine_vs_hf_processor=float(torch.nn.functional.cosine_similarity(ea, eb).min()),
                 pooler_output_equals_cls=bool(torch.allclose(out.pooler_output, out.last_hidden_state[:, 0])))
    print("DINOv2 checks:", check)

    pad_text = "then Resize((224, 224), bicubic), ImageNet mean/std (no centre-crop)"
    texts = dict(raw="official DINOv2 eval transform: Resize(256, bicubic) shorter side, CenterCrop(224), ImageNet mean/std",
                 padsq=f"{PAD_TEXT['padsq']}, {pad_text}", padwhite=f"{PAD_TEXT['padwhite']}, {pad_text}")
    for variant in variants:
        tf, text = (tf_raw if variant == "raw" else tf_pad), texts[variant]
        X = embed(cls, tf, imgs, variant)
        save(f"dinov2_vitl14_{variant}", X, dict(
            model="DINOv2 ViT-L/14 (no registers)", weights=f"hf:{repo}", hf_revision=rev,
            loader=f"transformers.AutoModel.from_pretrained('{repo}')",
            embedding_output="model(pixel_values).last_hidden_state[:, 0] (CLS token after final LayerNorm)",
            preprocessing=text, transform=repr(tf), checks=check))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--only", nargs="*", choices=["clip", "bioclip", "bioclip2", "dinov2"])
    ap.add_argument("--variants", nargs="*", choices=["raw", "padsq", "padwhite"], default=["raw", "padsq"])
    args = ap.parse_args()
    v = args.variants
    assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4 GPU"
    steps = args.only or ["clip", "bioclip", "bioclip2", "dinov2"]
    imgs = load_images(args.data)
    runners = dict(clip=lambda: clip(imgs, v),
                   bioclip=lambda: bioclip(imgs, "imageomics/bioclip", "bioclip", "BioCLIP ViT-B/16", v),
                   bioclip2=lambda: bioclip(imgs, "imageomics/bioclip-2", "bioclip2", "BioCLIP 2 ViT-L/14", v),
                   dinov2=lambda: dinov2(imgs, v))
    for step in steps:
        runners[step]()
        torch.cuda.empty_cache()  # the model was local to its function, so its memory is released here
    files = sorted(f for f in OUT.iterdir() if f.suffix in (".npy", ".json"))
    with zipfile.ZipFile("embeddings_out.zip", "w") as z:
        for f in files:
            z.write(f, f"embeddings/{f.name}")
    print("wrote embeddings_out.zip:", [f.name for f in files])
