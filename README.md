# HospitalEquipmentDataset

This repository builds a hospital equipment image dataset.

**Project mode**: internal research (non-redistributable).

## Core principle (internal research)

We still record **provenance** for every file (source URL, retrieval date, hashes, etc.) and apply strict quality controls (dedupe + segmentation sanity checks). We are not packaging raw images for redistribution.

Google is used for **discovery**, not as the source of truth for licensing.

Note: “fair use” and ML training permissions are jurisdiction- and use-case-specific. For anything customer-facing or high-stakes, get legal review and consider using licensed/open datasets.

## Recommended commands (end-to-end pipeline)

These are the most common commands to run the pipeline in order (Stage 01 → 04).

### 0) Install + env

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Set your Google API key (shell env) and ensure `google_info` contains your PSE `cx=...` snippet:

```bash
export GOOGLE_API_KEY="YOUR_KEY"
```

### 1) Collect candidates (Stage 01)

Broadest discovery (no `site:` restriction), paginated, resumable:

```bash
python scripts/01_collect_candidates.py \
  --env-file google_info \
  --resume \
  --no-site-restriction \
  --max-results-per-query 50 \
  --min-interval-s 1.2
```

### 2) Download images (Stage 02)

```bash
python scripts/02_download_images.py \
  --candidates data/manifests/candidates.jsonl \
  --out-images data/images \
  --out-manifest data/manifests/downloads.jsonl \
  --min-interval-s 0.5
```

### 3) Weakly supervised panoptic pseudo-labels (Stage 03, recommended)

This version is designed to **not over-penalize background**:
- **Panoptic map**: `0=VOID/unknown`, `1..N` instance ids (assumed class only)
- **Semantic map**: `255=IGNORE` everywhere except labeled pixels, which are `class_index+1`

```bash
python scripts/03_sam3_weak_panoptic.py \
  --downloads data/manifests/downloads.jsonl \
  --device cuda:0 \
  --min-score 0.5 \
  --all-classes \
  --resume
```

Outputs:
- `data/weak_panoptic/<class_id>/*_panoptic_id.png` (uint16)
- `data/weak_panoptic/<class_id>/*_semantic.png` (uint8, 255=IGNORE)
- `data/manifests/weak_panoptic.jsonl`

### 4) Export a weak-panoptic dataset split (Stage 04, recommended)

```bash
python scripts/04_export_weak_panoptic_dataset.py \
  --manifest data/manifests/weak_panoptic.jsonl \
  --out-dir data/weak_panoptic_dataset
```

Outputs:
- `data/weak_panoptic_dataset/images/{train,val,test}/`
- `data/weak_panoptic_dataset/panoptic_id/{train,val,test}/`
- `data/weak_panoptic_dataset/semantic/{train,val,test}/` (255=IGNORE)
- `data/weak_panoptic_dataset/classes.json`
- `data/weak_panoptic_dataset/splits.json`

### Optional baseline (semantic-only, not recommended for weak supervision)

These treat unlabeled pixels as background (strong negatives), which conflicts with the “prioritize non-background” goal:

```bash
python scripts/03_sam3_assumed_class_masks.py --device cuda:0 --min-score 0.5 --resume
python scripts/04_export_seg_dataset.py --out-dir data/seg_dataset
```

## Grounded-DINO + SAM3 demo (open-vocabulary panoptic-ish segmentation)

This demo was experimental; if you want it back, say so and I’ll re-add it in a GPU-friendly way.

## Planned acquisition pipeline (Google Custom Search JSON API)

High-level stages:

1. **Query generation**
   - Generate multiple search queries per class (synonyms + context + negative terms).

2. **Candidate retrieval (Google PSE / Custom Search JSON API)**
   - Call Custom Search JSON API with `searchType=image`.
   - Optionally bias via `rights` (Creative Commons / public domain labels) but do not trust it as final.
   - Store results in a manifest (JSONL) with rank, query, image URL, and source page URL.

3. **License verification (source-of-truth)**
   - For each candidate, fetch the **source page** (or known license endpoint) and determine:
     - license identifier (e.g., `CC-BY-4.0`)
     - attribution text / author (if applicable)
     - whether commercial use + derivatives are permitted
   - Reject anything that is not explicitly allowlisted.

4. **Download + provenance**
   - Download the image bytes.
   - Compute hashes (sha256) and store headers + final URL.
   - Save metadata alongside the file and into the manifest.

5. **Quality + dedupe**
   - Drop corrupted / too-small images, extreme aspect ratios.
   - Deduplicate via sha256 (exact) and perceptual hash (near-duplicate).

6. **Packaging**
   - Generate `ATTRIBUTIONS.md` (or CSV) from metadata.
   - Produce dataset releases with versioned manifests.

## Segmentation + bounding boxes (SAM3)

After downloading images, the next stage is to run **SAM3** to segment instances and export
bounding boxes per instance.

Install vision deps:

```bash
python -m pip install -e '.[vision]'
```

This installs **PyTorch >= 2.8.0** (as required by this project).

### Stage 02: download images (internal research)

```bash
python scripts/02_download_images.py \
  --candidates data/manifests/candidates.jsonl \
  --out-images data/images \
  --out-manifest data/manifests/downloads.jsonl \
  --min-interval-s 0.5
```

## Notes on weak supervision

### Weakly supervised panoptic setup (recommended)

If you want to **prioritize non-background accuracy**, do NOT treat unlabeled pixels as background.
Instead, encode them as **IGNORE/VOID** so they do not contribute to loss.

Use these stages instead of the semantic-only export:

```bash
python scripts/03_sam3_weak_panoptic.py --device cuda:0 --min-score 0.5 --resume
python scripts/04_export_weak_panoptic_dataset.py --out-dir data/weak_panoptic_dataset
```

What you get:
- **Panoptic instance map** (`uint16`): `0=VOID`, `1..N` instance ids (assumed class)
- **Semantic map** (`uint8`): `255=IGNORE` everywhere except labeled pixels, which are `class_index+1`

This is “weak panoptic”: instances exist, but only for the assumed class per image.

## Stage 05: Mask2Former training export (no enrichment)

Even if each image only has **one labeled class**, we can still train a **multi-class, multi-instance** model across the dataset
by treating everything unlabeled as **VOID/unknown** (not negative background).

This stage converts `03_sam3_weak_panoptic.py` outputs into **COCO Panoptic** format (what Mask2Former expects).

### 05) Export weak-panoptic labels to COCO Panoptic

```bash
python scripts/05_export_weak_panoptic_coco.py \
  --manifest data/manifests/weak_panoptic.jsonl \
  --out-dir data/weak_panoptic_coco
```

Outputs:
- `data/weak_panoptic_coco/images/{train,val,test}/`
- `data/weak_panoptic_coco/panoptic/{train,val,test}/` (**RGB COCO-panoptic PNGs**; VOID is 0)
- `data/weak_panoptic_coco/annotations/panoptic_{split}.json`

Important: COCO panoptic PNGs are **ID-encoded**, not “pretty” segmentation masks. For small segment ids (1,2,3,...) they will look almost black in normal image viewers. The true per-pixel segments are still there.

To visualize GT masks properly:

```bash
python scripts/08_vis_coco_panoptic_gt.py --data-dir data/weak_panoptic_coco --split val --num 20
```

### Mask2Former training note

Mask2Former training is typically done via **Detectron2/Mask2Former**, which (in practice) may require a separate environment
(Python 3.10–3.12) depending on wheels available for your CUDA/PyTorch combo.

## Stage 06: Train Mask2Former (Transformers, downloads weights if needed)

This repo includes a simple training script based on `transformers` (no Detectron2 required).
It trains `Mask2FormerForUniversalSegmentation` on the COCO-panoptic export from Stage 05.

### 06a) (Optional) Download the pretrained checkpoint first

```bash
python scripts/06_train_mask2former_hf.py \
  --model-id facebook/mask2former-swin-base-coco-panoptic \
  --download-only
```

### 06b) Train

```bash
python scripts/06_train_mask2former_hf.py \
  --data-dir data/weak_panoptic_coco \
  --model-id facebook/mask2former-swin-base-coco-panoptic \
  --device cuda:0 \
  --epochs 5 \
  --batch-size 2 \
  --size 640 \
  --freeze-mode class_only \
  --supervise-background \
  --fp16
```

Checkpoints are written under `runs/mask2former_weak_panoptic/` (`best/` and `last/`).

## Setup (when implementing)

- Create a Programmable Search Engine (PSE) and obtain:
  - **Custom Search Engine ID** (`GOOGLE_CSE_ID`)
  - **API key** (`GOOGLE_API_KEY`)

Environment variables:

- `GOOGLE_API_KEY`
- `GOOGLE_CSE_ID`

### Quick PSE / CSE ID creation (required)

The Custom Search JSON API **always requires** a `cx` (CSE ID). You can design domain filtering later, but you must create a PSE now to get the ID.

- Go to the Programmable Search Engine control panel: `https://programmablesearchengine.google.com/`
- Create a new search engine:
  - Set it to search the **entire web** (recommended to start)
  - Enable **Image search**
- Copy the **Search engine ID** (this is your `GOOGLE_CSE_ID`)

Domain filtering options (you can change later):
- Either restrict sites in the PSE settings, or keep PSE broad and add `site:commons.wikimedia.org` (etc.) directly in queries.

### Loading secrets locally

If you keep a local file like `google_info` containing `GOOGLE_API_KEY=...`, load it like:

```bash
set -a
source google_info
set +a
```

Do not commit secrets; this repo ignores `google_info` via `.gitignore`.

If you already exposed an API key publicly, rotate it in Google Cloud Console.

## Repository layout (planned)

- `configs/`: classes, query templates, source allowlist, license policy
- `src/`: modular pipeline code (retrieve / verify / download / process)
- `data/manifests/`: JSONL manifests (tracked)
- `data/images/`: downloaded images (gitignored; stored via external storage/DVC)


