from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from hosp_equip_dataset.ward_items import load_classes_from_markdown


def _tqdm(it, **kwargs):
    try:
        from tqdm import tqdm  # type: ignore

        return tqdm(it, **kwargs)
    except Exception:
        return it


def _id_to_rgb(seg_id: int) -> tuple[int, int, int]:
    # COCO panoptic uses 24-bit id encoding
    r = seg_id % 256
    g = (seg_id // 256) % 256
    b = (seg_id // (256 * 256)) % 256
    return r, g, b


def _iter_jsonl(path: str | Path):
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def main() -> int:
    """
    Stage 05 (no enrichment): export weak-panoptic labels to COCO Panoptic format for Mask2Former.

    Input:
    - data/manifests/weak_panoptic.jsonl (from scripts/03_sam3_weak_panoptic.py)
      Each row points at:
        - panoptic_id_path: uint16 PNG where 0=VOID, 1..N=instance ids (assumed class only)
        - semantic_path: uint8 PNG where 255=IGNORE (optional for training; kept for reference)

    Output:
    - out/
        images/{train,val,test}/
        panoptic/{train,val,test}/           (RGB PNG with COCO id encoding; VOID=0)
        annotations/panoptic_{split}.json    (COCO panoptic json)
        categories.json

    Notes:
    - This exports only "thing" categories (equipment). There are no "stuff" classes.
    - Unlabeled pixels remain VOID in panoptic PNG (no segments_info entry).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default="data/manifests/weak_panoptic.jsonl")
    ap.add_argument("--items-md", type=str, default="hospitalWardItems.md")
    ap.add_argument("--out-dir", type=str, default="data/weak_panoptic_coco")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--copy", action="store_true")
    args = ap.parse_args()

    in_path = Path(args.manifest)
    if not in_path.exists():
        raise SystemExit(f"Missing {in_path}. Run scripts/03_sam3_weak_panoptic.py first.")

    rows = list(_iter_jsonl(in_path))
    if not rows:
        raise SystemExit("No rows found in weak panoptic manifest.")

    classes = load_classes_from_markdown(args.items_md)
    # COCO panoptic categories (no background category; category ids start at 1)
    categories = [
        {"id": i + 1, "name": c.class_id, "supercategory": "equipment", "isthing": 1}
        for i, c in enumerate(classes)
    ]

    out_dir = Path(args.out_dir)
    for sub in [
        "images/train",
        "images/val",
        "images/test",
        "panoptic/train",
        "panoptic/val",
        "panoptic/test",
        "annotations",
    ]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n = len(rows)
    n_test = int(n * float(args.test_ratio))
    n_val = int(n * float(args.val_ratio))
    test_rows = rows[:n_test]
    val_rows = rows[n_test : n_test + n_val]
    train_rows = rows[n_test + n_val :]

    def link_or_copy(src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            return
        if args.copy:
            shutil.copy2(src, dst)
            return
        try:
            dst.symlink_to(src.resolve())
        except Exception:
            shutil.copy2(src, dst)

    import numpy as np
    from PIL import Image

    def export_split(split_name: str, split_rows: list[dict]):
        images = []
        annotations = []
        image_id_int = 1

        for r in _tqdm(split_rows, desc=f"Export {split_name}", unit="img"):
            image_id = r.get("image_id")
            ip = r.get("image_path")
            pan_id_path = r.get("panoptic_id_path")
            instances_path = r.get("instances_path")
            w = r.get("width")
            h = r.get("height")
            if not all(isinstance(x, str) for x in [image_id, ip, pan_id_path, instances_path]):
                continue
            if not (isinstance(w, int) and isinstance(h, int)):
                continue
            ipath = Path(ip)
            pidpath = Path(pan_id_path)
            instpath = Path(instances_path)
            if not (ipath.exists() and pidpath.exists() and instpath.exists()):
                continue

            img_dst = out_dir / "images" / split_name / ipath.name
            pan_dst = out_dir / "panoptic" / split_name / f"{image_id}.png"
            link_or_copy(ipath, img_dst)

            pan_id = np.array(Image.open(pidpath))
            if pan_id.ndim != 2:
                # unexpected format
                continue

            # Build RGB panoptic map
            pan_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            seg_ids = [int(x) for x in np.unique(pan_id) if int(x) != 0]
            segments_info = []

            # Load per-instance class mapping (instance_id -> class_index)
            inst_list = json.loads(instpath.read_text(encoding="utf-8"))
            inst_map = {int(it["instance_id"]): int(it["class_index"]) for it in inst_list if "instance_id" in it and "class_index" in it}

            for sid in seg_ids:
                m = pan_id == sid
                if not m.any():
                    continue
                ys, xs = np.where(m)
                x1 = int(xs.min())
                y1 = int(ys.min())
                x2 = int(xs.max()) + 1
                y2 = int(ys.max()) + 1
                area = int(m.sum())
                color = _id_to_rgb(sid)
                pan_rgb[m] = color
                # category_id is 1..K (ward_items ordering)
                ci = inst_map.get(int(sid), None)
                if ci is None:
                    continue
                category_id = int(ci + 1)
                segments_info.append(
                    {
                        "id": int(sid),
                        "category_id": category_id,
                        "area": area,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],  # COCO xywh
                        "iscrowd": 0,
                    }
                )

            if not segments_info:
                # no labeled instances -> skip
                continue

            Image.fromarray(pan_rgb).save(pan_dst)

            images.append({"id": image_id_int, "file_name": img_dst.name, "width": w, "height": h})
            annotations.append(
                {
                    "image_id": image_id_int,
                    "file_name": pan_dst.name,
                    "segments_info": segments_info,
                }
            )
            image_id_int += 1

        payload = {"images": images, "annotations": annotations, "categories": categories}
        (out_dir / "annotations" / f"panoptic_{split_name}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        return len(images)

    ntr = export_split("train", train_rows)
    nva = export_split("val", val_rows)
    nte = export_split("test", test_rows)

    (out_dir / "categories.json").write_text(json.dumps({"categories": categories}, indent=2), encoding="utf-8")
    print(f"Exported COCO-panoptic weak labels to {out_dir}")
    print(f"- train: {ntr}  val: {nva}  test: {nte}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


