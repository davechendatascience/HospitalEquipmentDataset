from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _rgb_to_id(rgb):
    import numpy as np

    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return r + 256 * g + 256 * 256 * b


def _id_to_rgb(seg_id: int):
    r = seg_id % 256
    g = (seg_id // 256) % 256
    b = (seg_id // (256 * 256)) % 256
    return r, g, b


def _palette_for_category(cat_id: int):
    # deterministic bright-ish palette
    base = (cat_id * 37) % 255
    return (int((base * 3) % 255), int((base * 7) % 255), int((base * 11) % 255))


def _overlay(image_rgb, seg_rgb, alpha: float = 0.5):
    import numpy as np

    img = image_rgb.astype(np.float32)
    seg = seg_rgb.astype(np.float32)
    out = img * (1.0 - alpha) + seg * alpha
    return out.clip(0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data/weak_panoptic_coco")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument("--checkpoint", type=str, default="runs/mask2former_weak_panoptic/best")
    ap.add_argument("--model-id", type=str, default=None, help="Fallback HF model id if checkpoint is missing.")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-dir", type=str, default="data/mask2former_eval_vis")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--overlap-threshold", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.45)
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
    from tqdm import tqdm

    data_dir = Path(args.data_dir)
    ann_path = data_dir / "annotations" / f"panoptic_{args.split}.json"
    if not ann_path.exists():
        raise SystemExit(f"Missing {ann_path}. Run scripts/05_export_weak_panoptic_coco.py first.")

    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    images = payload["images"]
    anns = {a["image_id"]: a for a in payload["annotations"]}
    # Dataset categories are 1..K
    categories = {c["id"]: c["name"] for c in payload.get("categories", [])}

    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        processor = Mask2FormerImageProcessor.from_pretrained(str(ckpt))
        model = Mask2FormerForUniversalSegmentation.from_pretrained(str(ckpt))
    else:
        if not args.model_id:
            raise SystemExit(f"Checkpoint not found at {ckpt}. Provide --model-id to use a HF model.")
        processor = Mask2FormerImageProcessor.from_pretrained(args.model_id)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_id)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model.to(device)
    model.eval()

    out_dir = Path(args.out_dir) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    idxs = list(range(len(images)))
    rng.shuffle(idxs)
    idxs = idxs[: max(1, int(args.num))]

    # Metric: pixel accuracy on labeled (non-VOID) GT pixels only
    total_labeled = 0
    total_correct = 0

    for k, idx in enumerate(tqdm(idxs, desc="eval", unit="img")):
        info = images[idx]
        image_id_int = info["id"]
        ann = anns.get(image_id_int)
        if ann is None:
            continue

        img_path = data_dir / "images" / args.split / info["file_name"]
        gt_pan_path = data_dir / "panoptic" / args.split / ann["file_name"]
        if not img_path.exists() or not gt_pan_path.exists():
            continue

        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        gt_rgb = np.array(Image.open(gt_pan_path).convert("RGB"), dtype=np.uint8)
        gt_ids = _rgb_to_id(gt_rgb)

        inputs = processor(images=img, return_tensors="pt")
        inputs = {k2: v.to(device) for k2, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)

        pred = processor.post_process_panoptic_segmentation(
            outputs,
            threshold=float(args.threshold),
            mask_threshold=float(args.mask_threshold),
            overlap_mask_area_threshold=float(args.overlap_threshold),
            target_sizes=[(h, w)],
        )[0]

        pred_seg = pred["segmentation"]  # (H,W) int64 tensor (segment ids)
        if isinstance(pred_seg, torch.Tensor):
            pred_seg = pred_seg.detach().cpu().numpy()
        pred_seg = pred_seg.astype(np.int32)

        # Convert pred segment ids -> dataset category_id map using segments_info.
        # HF post_process returns label_id as contiguous 0..K-1; dataset category_id is 1..K.
        pred_cat = np.zeros((h, w), dtype=np.int32)
        for s in pred.get("segments_info", []):
            sid = int(s["id"])
            if "label_id" in s:
                cid = int(s["label_id"]) + 1
            else:
                cid = int(s.get("category_id", 0))
            pred_cat[pred_seg == sid] = int(cid)

        # Build a color visualization by category id
        pred_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for cid in np.unique(pred_cat):
            if cid == 0:
                continue
            pred_rgb[pred_cat == cid] = _palette_for_category(int(cid))

        gt_cat = np.zeros((h, w), dtype=np.int32)
        for s in ann["segments_info"]:
            sid = int(s["id"])
            cid = int(s["category_id"])
            gt_cat[gt_ids == sid] = cid

        gt_vis = np.zeros((h, w, 3), dtype=np.uint8)
        for cid in np.unique(gt_cat):
            if cid == 0:
                continue
            gt_vis[gt_cat == cid] = _palette_for_category(int(cid))

        # Metric on labeled pixels only (gt_ids != 0)
        labeled = gt_ids != 0
        if labeled.any():
            total_labeled += int(labeled.sum())
            total_correct += int((pred_cat[labeled] == gt_cat[labeled]).sum())

        img_np = np.array(img, dtype=np.uint8)
        gt_overlay = _overlay(img_np, gt_vis, alpha=float(args.alpha))
        pred_overlay = _overlay(img_np, pred_rgb, alpha=float(args.alpha))

        # Side-by-side
        canvas = np.zeros((h, w * 3, 3), dtype=np.uint8)
        canvas[:, 0:w] = img_np
        canvas[:, w : 2 * w] = gt_overlay
        canvas[:, 2 * w : 3 * w] = pred_overlay

        out_path = out_dir / f"{k:03d}_{image_id_int}.png"
        Image.fromarray(canvas).save(out_path)

        # Write a small JSON with segment labels for debugging
        meta = {
            "image_id": image_id_int,
            "file_name": info["file_name"],
            "gt_panoptic": ann["file_name"],
            "pred_segments": [
                {
                    "id": int(s["id"]),
                    "label_id": int(s.get("label_id", s.get("category_id", 0))),
                    "label_name": (
                        model.config.id2label.get(int(s["label_id"]))  # 0-based label space
                        if "label_id" in s and hasattr(model, "config") and hasattr(model.config, "id2label")
                        else categories.get(int(s.get("category_id", 0)), None)
                    ),
                    "score": float(s.get("score", 0.0)) if s.get("score", None) is not None else None,
                }
                for s in pred.get("segments_info", [])
            ],
        }
        (out_dir / f"{k:03d}_{image_id_int}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    acc = (total_correct / total_labeled) if total_labeled else 0.0
    print(f"Saved visualizations to: {out_dir}")
    print(f"Labeled-pixel accuracy (GT non-VOID only): {acc:.4f}  ({total_correct}/{total_labeled})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


