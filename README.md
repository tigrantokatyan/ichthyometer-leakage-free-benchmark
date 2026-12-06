# Leakage-free benchmark for the Ichthyometer fish species dataset

Split files, code and results for a reproducibility audit and leakage-free benchmark of the species classification data released with

> M. Signaroli *et al.*, "An angler-friendly AI pipeline for self-reporting and automatic catch analysis in recreational fisheries," *Fish and Fisheries*, vol. 27, no. 3, pp. 627–642, 2026, doi: [10.1111/faf.70073](https://doi.org/10.1111/faf.70073).

The original code and data are at [AtalaIA-DT/Ichthyometer](https://github.com/AtalaIA-DT/Ichthyometer). This repository does not redistribute their images, model weights or notebook.

## What is here

- **Photo-grouped splits.** The 912 released crops include several crops of the same photograph, and 8 pairs that are the same picture saved twice. Our splits keep all crops of one photograph (and each same-picture pair) in the same subset: 12 training, 4 validation and 8 test crops per category, for 5 seeds.
- **Reference results** for four frozen image encoders (OpenCLIP ViT-H/14, BioCLIP, BioCLIP 2, DINOv2 ViT-L/14) with a nearest-prototype cosine classifier, including the effect of padding the crops to a square, the effect of a naive per-image split, few-shot addition of 10 held-out species, and unknown-species detection.
- **All scripts** that produced the splits, the dataset audit and the results.

Main results (splits v3, 38 categories, mean ± std over 5 split seeds, 5-shot and AUROC: mean ± std over 50 runs):

| Backbone | Accuracy, padded (%) | Accuracy, centre-crop (%) | 5-shot new species (%) | Unknown-species AUROC |
|---|---|---|---|---|
| OpenCLIP ViT-H/14 | 71.6 ± 1.7 | 59.8 ± 2.3 | 61.6 ± 6.7 | 0.691 ± 0.077 |
| BioCLIP ViT-B/16 | 70.9 ± 1.5 | 49.1 ± 2.5 | 59.2 ± 5.9 | 0.722 ± 0.061 |
| BioCLIP 2 ViT-L/14 | **83.9 ± 2.2** | 58.8 ± 1.8 | **78.0 ± 4.9** | **0.820 ± 0.032** |
| DINOv2 ViT-L/14 | 71.4 ± 2.8 | **64.8 ± 2.3** | 62.1 ± 6.9 | 0.680 ± 0.065 |

All tables are in [`results/main_results_v3.md`](results/main_results_v3.md).

## Repository layout

```
data/        dataset manifest, excluded files, split files and photo groups
scripts/     all code (run from the repository root)
results/     result files: results/v3 = final results, results/dupsens = duplicate-grouping sensitivity,
             files directly in results/ = splits v2 ("before" reference) and the dataset audit
embeddings/  expected hashes of the 8 embedding files (the embeddings themselves are not included)
```

### Data files

| File | Content |
|---|---|
| `data/dataset_manifest.csv` | the 912 crops: category (folder), file name, file-name scheme, photo key (crops of the same photograph share a key) |
| `data/data_fixes.csv` | 3 byte-identical duplicate files that are excluded (2 of them sit in a different category than their copy) |
| `data/splits_v3.csv` | **canonical splits**: 5 seeds, column `grouped` = photo-grouped split (train/val/test), column `naive` = per-image split (only for the leakage comparison) |
| `data/splits_v3_37cls.csv` | splits v3 without *Trachinus araneus* (the 37 classes of the base paper's confusion matrix) |
| `data/splits.csv` | splits v2: photo groups only, before the 8 same-picture pairs were merged ("before" reference) |
| `data/dup_groups.csv`, `data/splits_T0*.csv` | photo groups and splits after merging same-category pairs with DINOv2 cosine ≥ T (T = 0.97 gives splits v3) |
| `data/dup_groups_clip.csv`, `data/splits_T0*clip.csv` | the same with groups defined by CLIP similarity (control) |

The 8 same-picture pairs are listed in `results/same_picture_pairs.csv`.

**Mixed-name categories.** *Labrus merula*, *Spicara maena*, *Pagellus erythrinus* and *Serranus cabrilla* contain files named after another species. We keep the folder labels but never hold these categories out in the few-shot experiment.

## Reproducing the results

### 1. Get the images

The images are not included here. Get them from the original repository at commit `08134e9`:

```bash
git clone https://github.com/AtalaIA-DT/Ichthyometer upstream
git -C upstream checkout 08134e9
cp -r upstream/dataset ./dataset
```

The Zenodo archive of the original work (doi [10.5281/zenodo.18462635](https://doi.org/10.5281/zenodo.18462635), v1.0.1) contains the same files and can be used instead. `scripts/extract_embeddings_colab.py` checks the images against the expected hash before extracting anything.

### 2. Set up the environment

Python 3.12. A CPU is enough for everything except the embedding extraction.

```bash
pip install -r requirements.txt
```

### 3. Extract the embeddings (GPU, e.g. Google Colab T4)

The embeddings are not included. Regenerate them with a GPU. On Google Colab (Runtime → Change runtime type → T4 GPU):

```python
# Cell 1, then restart the session (Runtime → Restart session)
!pip install open_clip_torch==3.3.0
```

```python
# Cell 2: get this repository and the images
!git clone https://github.com/tigrantokatyan/ichthyometer-leakage-free-benchmark
%cd ichthyometer-leakage-free-benchmark
!git clone https://github.com/AtalaIA-DT/Ichthyometer upstream
!git -C upstream checkout 08134e9
!cp -r upstream/dataset ./dataset
```

```python
# Cell 3: extract all 8 embedding files and check them
!python scripts/extract_embeddings_colab.py
!python scripts/verify_embeddings.py
```

```python
# Cell 4: download, then unzip into the repository root on your machine (creates embeddings/*.npy and *.json)
from google.colab import files
files.download("embeddings_out.zip")
```

### 4. Check the embeddings

```bash
python scripts/verify_embeddings.py
```

- **Exact check.** The script compares the SHA-256 of each array with `embeddings/expected_hashes.csv`. With the environment below, all 8 should match.
- **Tolerant check.** A different GPU, driver or library version can change the last bits of the floats, so that the hashes differ although the embeddings are correct. In that case, run step 5: the result CSV files should then be unchanged or differ by one or two test images (0.3–0.7 points) per seed.

Environment of the published hashes: Google Colab, Tesla T4, Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1, open_clip 3.3.0, transformers 5.22.1, huggingface_hub 1.33.0, Pillow 11.3.0, numpy 2.4.6, batch size 32, float32. The Hugging Face revisions of BioCLIP, BioCLIP 2 and DINOv2 are recorded in each `embeddings/*.json`.

**Padding colour.** `padsq` pads each crop with the median colour of its border pixels, which is white (255, 255, 255) for all 912 crops. `python scripts/extract_embeddings_colab.py --variants padwhite` pads with white explicitly and gives the same hashes as `padsq`.

### 5. Rerun the experiments

From the repository root:

```bash
# baselines: 4 backbones x 2 preprocessings (raw = centre-crop, padsq = padded to square)
for e in clip_vith14 bioclip bioclip2 dinov2_vitl14
do
  for v in raw padsq
  do
    python scripts/baseline.py ${e}_${v}
  done
done
# 37-class comparison
for e in clip_vith14 bioclip bioclip2 dinov2_vitl14
do
  python scripts/baseline.py ${e}_padsq splits_v3_37cls.csv
done
# few-shot and unknown-species detection
for e in clip_vith14 bioclip bioclip2 dinov2_vitl14
do
  python scripts/fewshot.py ${e}_padsq
done
# accuracy by image source, then all tables
python scripts/by_source.py
python scripts/summarize_v3.py
```

The scripts overwrite the files in `results/`. With matching embeddings, `git diff results/` shows no change in the CSV files, and the JSON files change only in their date and commit fields. Example: `scripts/baseline.py clip_vith14_padsq` gives 71.6 ± 1.7% over the 5 seeds.

**Splits.** The split files are provided, so regenerating them is optional. To rebuild them: `scripts/make_splits.py` (v2), `scripts/dup_groups.py` (needs the DINOv2 embeddings), `scripts/make_splits_dup.py` (v3 and the sensitivity splits), `scripts/make_splits_v3_37cls.py`. The CLIP-defined control groups come from `python scripts/dup_groups.py clip_vith14_padsq 0.90 0.935` followed by `python scripts/make_splits_dup.py dup_groups_clip.csv`. Splits from other thresholds are evaluated with e.g. `python scripts/baseline.py dinov2_vitl14_padsq splits_T090.csv` (results go to `results/dupsens/`), and summarised with `scripts/dup_sensitivity.py`.

**Dataset audit** (needs the images): `scripts/audit_sources.py` (builds the manifest), `scripts/check_labels.py`, `scripts/check_shapes.py`, `scripts/neardup.py` and `scripts/imgsim.py` (near-duplicate search and pixel checks), `scripts/count_photo_groups.py`. `scripts/check_claims.py` recomputes the numbers reported in the paper from the result files.

**Released adapter.** The result files `results/v3/baseline_clip_vith14_*_adapter*` and `results/baseline_clip_vith14_*_adapter*` contain the accuracy of the original authors' released adapter on our splits. They are given for reference only and are not comparable with our results: the adapter was trained on a per-image split of the same crops, so part of our test images were very likely in its training data. The code that applies the adapter is not part of this repository, so these files cannot be regenerated with it.

## Citation

If you use the split files or results, please cite the original work (above) and our paper:

> T. Tokatyan, S. Sardaryan, and S. Kumar, "Species Classification for Angler Catch Reporting: A Reproducibility Audit and Leakage-Free Benchmark," manuscript, American University of Armenia, 2026.

## Licence

- Everything in this repository: [MIT](LICENSE).
- The images belong to the original authors and are subject to the licence of the [original repository](https://github.com/AtalaIA-DT/Ichthyometer).

## Acknowledgements

We thank the authors of the original work for releasing their inference code and classification data, which made this study possible.
