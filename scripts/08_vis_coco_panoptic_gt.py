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


def _palette_for_category(cat_id: int):
    # deterministic bright-ish palette
    base = (cat_id * 37) % 255
    return (int((base * 3) % 255), int((base * 7) % 255), int((base * 11) % 255))


def _overlay(image_rgb, seg_rgb, alpha: float):
    import numpy as np

    img = image_rgb.astype(np.float32)
    seg = seg_rgb.astype(np.float32)
    out = img * (1.0 - alpha) + seg * alpha
    return out.clip(0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data/weak_panoptic_coco")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument("--out-dir", type=str, default="data/panoptic_gt_vis")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--alpha", type=float, default=0.45)
    args = ap.parse_args()

    import numpy as np
    from PIL import Image
    from tqdm import tqdm

    data_dir = Path(args.data_dir)
    ann_path = data_dir / "annotations" / f"panoptic_{args.split}.json"
    if not ann_path.exists():
        raise SystemExit(f"Missing {ann_path}. Run scripts/05_export_weak_panoptic_coco.py first.")

    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    images = payload["images"]
    anns = {a["image_id"]: a for a in payload["annotations"]}
    categories = {c["id"]: c["name"] for c in payload.get("categories", [])}

    out_dir = Path(args.out_dir) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    idxs = list(range(len(images)))
    rng.shuffle(idxs)
    idxs = idxs[: max(1, int(args.num))]

    for k, idx in enumerate(tqdm(idxs, desc="vis_gt", unit="img")):
        info = images[idx]
        image_id_int = info["id"]
        ann = anns.get(image_id_int)
        if ann is None:
            continue

        img_path = data_dir / "images" / args.split / info["file_name"]
        pan_path = data_dir / "panoptic" / args.split / ann["file_name"]
        if not img_path.exists() or not pan_path.exists():
            continue

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        pan_rgb = np.array(Image.open(pan_path).convert("RGB"), dtype=np.uint8)
        seg_ids = _rgb_to_id(pan_rgb)

        # Build category_id map from segments_info
        cat_map = np.zeros((h, w), dtype=np.int32)
        for s in ann["segments_info"]:
            sid = int(s["id"])
            cid = int(s["category_id"])
            cat_map[seg_ids == sid] = cid

        vis = np.zeros((h, w, 3), dtype=np.uint8)
        for cid in np.unique(cat_map):
            if cid == 0:
                continue
            vis[cat_map == cid] = _palette_for_category(int(cid))

        img_np = np.array(img, dtype=np.uint8)
        over = _overlay(img_np, vis, alpha=float(args.alpha))

        canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
        canvas[:, 0:w] = img_np
        canvas[:, w : 2 * w] = over

        out_img = out_dir / f"{k:03d}_{image_id_int}.png"
        Image.fromarray(canvas).save(out_img)

        # Save a tiny legend json
        legend = {
            "image_id": image_id_int,
            "file_name": info["file_name"],
            "panoptic_file": ann["file_name"],
            "segments": [
                {"id": int(s["id"]), "category_id": int(s["category_id"]), "category_name": categories.get(int(s["category_id"]))}
                for s in ann["segments_info"]
            ],
        }
        (out_dir / f"{k:03d}_{image_id_int}.json").write_text(json.dumps(legend, indent=2), encoding="utf-8")

    print(f"Saved GT overlays to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


