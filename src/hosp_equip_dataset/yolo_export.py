from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class YoloClass:
    class_id: str
    name: str
    index: int


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_class_map_from_items_md(items_md: str | Path) -> list[YoloClass]:
    """
    Uses the same parsing rules as stage 01.
    """
    from .ward_items import load_classes_from_markdown

    classes = load_classes_from_markdown(items_md)
    return [YoloClass(class_id=c.class_id, name=c.name, index=i) for i, c in enumerate(classes)]


def _clip_box_xyxy(x1: float, y1: float, x2: float, y2: float, w: int, h: int):
    x1 = max(0.0, min(float(w - 1), float(x1)))
    y1 = max(0.0, min(float(h - 1), float(y1)))
    x2 = max(0.0, min(float(w - 1), float(x2)))
    y2 = max(0.0, min(float(h - 1), float(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _xyxy_to_yolo_norm(x1: float, y1: float, x2: float, y2: float, w: int, h: int):
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / w, cy / h, bw / w, bh / h


def export_yolo_dataset(
    *,
    downloads_jsonl: str | Path,
    boxes_jsonl: str | Path,
    items_md: str | Path,
    out_dir: str | Path = "data/yolo_dataset",
    val_ratio: float = 0.2,
    seed: int = 1337,
    copy_images: bool = False,
    use_full_image_box_if_empty: bool = False,
    skip_images_with_no_boxes: bool = True,
) -> Path:
    """
    Stage 04a: Export a YOLO dataset suitable for Ultralytics.

    Inputs:
    - downloads manifest: provides image_id, class_id, local_path
    - boxes manifest: provides boxes per image_id in pixel xyxy

    Output structure:
      out_dir/
        images/{train,val}/
        labels/{train,val}/
        data.yaml

    Important assumption:
    - We label every instance box with the *image's* `class_id`.
      (SAM gives instance proposals; class-specific instance labeling is a separate problem.)
    """
    import yaml
    from PIL import Image

    out_dir = Path(out_dir)
    images_train = out_dir / "images" / "train"
    images_val = out_dir / "images" / "val"
    labels_train = out_dir / "labels" / "train"
    labels_val = out_dir / "labels" / "val"
    for p in [images_train, images_val, labels_train, labels_val]:
        p.mkdir(parents=True, exist_ok=True)

    classes = load_class_map_from_items_md(items_md)
    id_to_cls = {c.class_id: c for c in classes}

    # Build image_id -> local_path, class_id
    images: dict[str, dict[str, str]] = {}
    for row in iter_jsonl(downloads_jsonl):
        image_id = row.get("image_id")
        class_id = row.get("class_id")
        local_path = row.get("local_path")
        if isinstance(image_id, str) and isinstance(class_id, str) and isinstance(local_path, str):
            if class_id in id_to_cls:
                images[image_id] = {"class_id": class_id, "local_path": local_path}

    # Build image_id -> boxes
    boxes_map: dict[str, list[dict[str, Any]]] = {}
    for row in iter_jsonl(boxes_jsonl):
        image_id = row.get("image_id")
        boxes = row.get("boxes_xyxy")
        if isinstance(image_id, str) and isinstance(boxes, list):
            boxes_map[image_id] = [b for b in boxes if isinstance(b, dict)]

    # Deterministic split by image_id
    rng = random.Random(seed)
    image_ids = sorted(images.keys())
    rng.shuffle(image_ids)
    n_val = int(len(image_ids) * float(val_ratio))
    val_ids = set(image_ids[:n_val])

    for image_id in image_ids:
        meta = images[image_id]
        image_level_class_id = meta["class_id"]
        src_path = Path(meta["local_path"])
        if not src_path.exists():
            continue

        split = "val" if image_id in val_ids else "train"
        img_dst_dir = images_val if split == "val" else images_train
        lbl_dst_dir = labels_val if split == "val" else labels_train

        # Copy or symlink image
        img_dst = img_dst_dir / src_path.name
        if not img_dst.exists():
            if copy_images:
                shutil.copy2(src_path, img_dst)
            else:
                try:
                    img_dst.symlink_to(src_path.resolve())
                except Exception:
                    shutil.copy2(src_path, img_dst)

        # Read size
        with Image.open(src_path) as im:
            w, h = im.size

        # Write label file
        bxs = boxes_map.get(image_id, [])
        lines: list[str] = []
        for b in bxs:
            # NEW: stage03 can emit per-box class_id (multi-class). Fallback to image class.
            class_id = b.get("class_id") if isinstance(b.get("class_id"), str) else image_level_class_id
            if class_id not in id_to_cls:
                continue
            cls_index = id_to_cls[class_id].index

            x1 = b.get("x1")
            y1 = b.get("y1")
            x2 = b.get("x2")
            y2 = b.get("y2")
            if not all(isinstance(v, (int, float)) for v in [x1, y1, x2, y2]):
                continue
            clipped = _clip_box_xyxy(float(x1), float(y1), float(x2), float(y2), w, h)
            if not clipped:
                continue
            xc, yc, bw, bh = _xyxy_to_yolo_norm(*clipped, w, h)
            lines.append(f"{cls_index} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        if not lines and skip_images_with_no_boxes and not use_full_image_box_if_empty:
            # Skip images SAM produced no boxes for (common request for cleaner training data).
            continue

        if not lines and use_full_image_box_if_empty:
            # Use the image-level class id for fallback
            if image_level_class_id in id_to_cls:
                cls_index = id_to_cls[image_level_class_id].index
                lines.append(f"{cls_index} 0.500000 0.500000 1.000000 1.000000")

        (lbl_dst_dir / f"{img_dst.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    data_yaml = out_dir / "data.yaml"
    data = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": [c.name for c in classes],
    }
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return data_yaml


