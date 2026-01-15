from __future__ import annotations

import argparse
import json
from pathlib import Path

from hosp_equip_dataset.download_images import iter_jsonl
from hosp_equip_dataset.ward_items import load_classes_from_markdown


def _mask_to_bool_2d(mask, h: int, w: int):
    import numpy as np
    import torch

    m = mask
    if isinstance(m, torch.Tensor):
        m = m.detach().cpu().numpy()
    m = np.asarray(m)
    m = np.squeeze(m)
    if m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    if m.ndim == 3 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim != 2:
        return None
    if m.shape != (h, w):
        if m.shape == (w, h):
            m = m.T
        else:
            return None
    if m.dtype != bool:
        # If probs/logits, use >0.5; else treat >0 as fg
        if m.dtype.kind == "f":
            m = m > 0.5
        else:
            m = m > 0
    return m


def main() -> int:
    """
    Stage 03 (weak-panoptic):

    For each image we assume ONE class label (from downloads.jsonl).
    We prompt SAM3 with that class and keep *instance-separated* masks.

    Weak supervision principle:
    - Foreground instance pixels are supervised (non-background class)
    - Everything else is UNKNOWN, not negative background.
      We encode that as VOID/IGNORE in semantic targets.

    Outputs per image_id:
    - panoptic_id.png (uint16): 0 = VOID/unknown, 1..N = instance ids (assumed class)
    - semantic.png (uint8): 255 = IGNORE, (class_index+1) = assumed class pixels
      (We do NOT label background as 0; background is intentionally ignored.)
    - instances.json (metadata: boxes/scores/areas)
    - manifest JSONL row linking image->labels
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--downloads", type=str, default="data/manifests/downloads.jsonl")
    ap.add_argument("--items-md", type=str, default="hospitalWardItems.md")
    ap.add_argument("--out-dir", type=str, default="data/weak_panoptic")
    ap.add_argument("--out-manifest", type=str, default="data/manifests/weak_panoptic.jsonl")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument(
        "--all-classes",
        action="store_true",
        help="If set, run SAM3 for ALL class names per image (single set_image, loop prompts) and build a multi-class panoptic map.",
    )
    ap.add_argument(
        "--nms-iou",
        type=float,
        default=0.8,
        help="Mask-IoU NMS threshold. If a candidate mask overlaps a kept mask above this IoU, the lower-score instance is suppressed.",
    )
    ap.add_argument(
        "--nms-same-class-only",
        action="store_true",
        help="If set (default), apply mask NMS only among candidates of the same class_index.",
    )
    ap.add_argument(
        "--prompt-template",
        type=str,
        default="{name}",
        help="Text prompt template for SAM3 (assumed class only).",
    )
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    # SAM3 import (installed or repo-local)
    try:
        from sam3.model_builder import build_sam3_image_model  # type: ignore
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore
    except Exception:
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo_root / "sam3"))
        from sam3.model_builder import build_sam3_image_model  # type: ignore
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    classes = load_classes_from_markdown(args.items_md)
    class_ids = [c.class_id for c in classes]
    id_to_name = {c.class_id: c.name for c in classes}
    id_to_index = {cid: i for i, cid in enumerate(class_ids)}  # 0-based

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if args.resume and out_manifest.exists():
        for row in iter_jsonl(out_manifest):
            iid = row.get("image_id")
            if isinstance(iid, str):
                done.add(iid)

    model = build_sam3_image_model()
    try:
        model.to(device)
    except Exception:
        pass
    try:
        model.eval()
    except Exception:
        pass
    proc = Sam3Processor(model, device=device, confidence_threshold=float(args.min_score))

    processed = 0
    with out_manifest.open("a" if args.resume else "w", encoding="utf-8") as mf:
        for row in iter_jsonl(args.downloads):
            if args.max_images is not None and processed >= args.max_images:
                break

            image_id = row.get("image_id")
            class_id = row.get("class_id")
            local_path = row.get("local_path")
            if not (isinstance(image_id, str) and isinstance(class_id, str) and isinstance(local_path, str)):
                continue
            if class_id not in id_to_index:
                continue
            if args.resume and image_id in done:
                continue

            img_path = Path(local_path)
            if not img_path.exists():
                continue

            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                done.add(image_id)
                continue

            w, h = img.size
            state = proc.set_image(img)

            candidates: list[dict] = []

            def add_candidates_for_class(cid: str):
                prompt = args.prompt_template.format(name=id_to_name.get(cid, cid), class_id=cid)
                try:
                    out = proc.set_text_prompt(prompt=prompt, state=state)
                except Exception:
                    return
                masks = out.get("masks")
                scores = out.get("scores")
                if masks is None or scores is None:
                    return
                try:
                    n = min(len(masks), len(scores))
                except Exception:
                    return

                for i in range(n):
                    s = scores[i]
                    try:
                        score = float(s.detach().cpu().reshape(-1)[0]) if hasattr(s, "detach") else float(s)
                    except Exception:
                        score = 0.0
                    if score < float(args.min_score):
                        continue
                    m2 = _mask_to_bool_2d(masks[i], h=h, w=w)
                    if m2 is None:
                        continue
                    area = int(m2.sum())
                    if area < int(args.min_area):
                        continue
                    candidates.append(
                        {
                            "score": float(score),
                            "mask": m2,
                            "area": int(area),
                            "class_id": cid,
                            "class_index": int(id_to_index[cid]),
                        }
                    )

            if args.all_classes:
                for cid in class_ids:
                    add_candidates_for_class(cid)
            else:
                add_candidates_for_class(class_id)

            if not candidates:
                done.add(image_id)
                continue

            # Compose panoptic id map by descending score across all candidates
            candidates.sort(key=lambda d: float(d["score"]), reverse=True)
            # Mask-level NMS to suppress duplicate instances with large overlaps
            kept: list[dict] = []

            def iou(a, b) -> float:
                inter = (a & b).sum()
                if inter <= 0:
                    return 0.0
                union = (a | b).sum()
                return float(inter) / float(union) if union > 0 else 0.0

            for c in candidates:
                m = c["mask"]
                ci = int(c["class_index"])
                drop = False
                for k0 in kept:
                    if args.nms_same_class_only and int(k0["class_index"]) != ci:
                        continue
                    if iou(m, k0["mask"]) >= float(args.nms_iou):
                        drop = True
                        break
                if not drop:
                    kept.append(c)
            candidates = kept

            panoptic = np.zeros((h, w), dtype=np.uint16)  # 0 = VOID/unknown
            instances: list[dict] = []
            next_inst_id = 1

            for c in candidates:
                m2 = c["mask"]
                fill = m2 & (panoptic == 0)
                if not fill.any():
                    continue
                panoptic[fill] = next_inst_id

                ys, xs = np.where(m2)
                x1 = float(xs.min()) if xs.size else 0.0
                y1 = float(ys.min()) if ys.size else 0.0
                x2 = float(xs.max() + 1) if xs.size else 0.0
                y2 = float(ys.max() + 1) if ys.size else 0.0
                x1 = max(0.0, min(x1, float(w)))
                y1 = max(0.0, min(y1, float(h)))
                x2 = max(0.0, min(x2, float(w)))
                y2 = max(0.0, min(y2, float(h)))
                bb = [x1, y1, x2, y2]

                instances.append(
                    {
                        "instance_id": int(next_inst_id),
                        "class_id": c["class_id"],
                        "class_index": int(c["class_index"]),
                        "score": float(c["score"]),
                        "area": int(c["area"]),
                        "box_xyxy": bb,
                    }
                )
                next_inst_id += 1

            if not instances:
                done.add(image_id)
                continue

            # semantic map: IGNORE everywhere except labeled instance pixels
            IGNORE = 255
            semantic = np.full((h, w), IGNORE, dtype=np.uint8)
            # For multi-class: fill semantic by instance_id -> class_index+1
            for inst in instances:
                sid = int(inst["instance_id"])
                label_val = int(inst["class_index"] + 1)
                semantic[panoptic == sid] = label_val

            out_img_dir = out_root / ("_all_classes" if args.all_classes else class_id)
            out_img_dir.mkdir(parents=True, exist_ok=True)
            pan_path = out_img_dir / f"{image_id}_panoptic_id.png"
            sem_path = out_img_dir / f"{image_id}_semantic.png"
            inst_path = out_img_dir / f"{image_id}_instances.json"

            Image.fromarray(panoptic).save(pan_path)
            Image.fromarray(semantic, mode="L").save(sem_path)
            inst_path.write_text(json.dumps(instances, indent=2), encoding="utf-8")

            rec = {
                "image_id": image_id,
                "class_id": None if args.all_classes else class_id,
                "class_index": None if args.all_classes else int(id_to_index[class_id]),
                "image_path": str(img_path),
                "width": int(w),
                "height": int(h),
                "panoptic_id_path": str(pan_path),
                "semantic_path": str(sem_path),
                "instances_path": str(inst_path),
                "ignore_value": 255,
                "all_classes": bool(args.all_classes),
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            processed += 1
            done.add(image_id)

    print(f"Wrote {processed} weak-panoptic labels under {out_root} and manifest {out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


