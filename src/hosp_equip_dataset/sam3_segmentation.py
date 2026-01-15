from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Box:
    # Pixel coordinates: [x1, y1, x2, y2]
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    area: int


@dataclass(frozen=True)
class Instance:
    box: Box
    mask: Any  # numpy array (HxW bool); kept untyped to avoid hard dependency in annotations
    class_id: str | None = None
    class_name: str | None = None


def _to_cpu_numpy(x):
    """
    Best-effort conversion:
    - torch Tensor (cpu/cuda) -> numpy on CPU
    - numpy / list-like -> numpy
    """
    try:
        import torch  # type: ignore

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass

    import numpy as np  # type: ignore

    return np.asarray(x)


def _mask_to_bool_2d(mask):
    import numpy as np  # type: ignore

    m = _to_cpu_numpy(mask)
    # squeeze trivial dims: (1,H,W) -> (H,W)
    while getattr(m, "ndim", 0) > 2 and m.shape[0] == 1:
        m = m[0]
    m = np.asarray(m)
    if m.ndim != 2:
        return None
    # Convert to bool; if float/probabilities, treat >0 as foreground
    if m.dtype != bool:
        m = m > 0
    return m


def _bbox_from_mask(mask) -> tuple[int, int, int, int] | None:
    """
    mask: HxW boolean or {0,1} array-like
    """
    import numpy as np  # type: ignore

    m = _mask_to_bool_2d(mask)
    if m is None or not np.any(m):
        return None
    ys, xs = np.where(m)
    y1 = int(ys.min())
    y2 = int(ys.max())
    x1 = int(xs.min())
    x2 = int(xs.max())
    return x1, y1, x2, y2


def _area_from_mask(mask) -> int:
    import numpy as np  # type: ignore

    m = _mask_to_bool_2d(mask)
    if m is None:
        return 0
    return int(np.sum(m))


def _box_iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.x1, a.y1, a.x2, a.y2
    bx1, by1, bx2, by2 = b.x1, b.y1, b.x2, b.y2

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1 + 1)
    ih = max(0, iy2 - iy1 + 1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    a_area = (ax2 - ax1 + 1) * (ay2 - ay1 + 1)
    b_area = (bx2 - bx1 + 1) * (by2 - by1 + 1)
    return inter / float(a_area + b_area - inter)


def nms_boxes(boxes: list[Box], iou_thresh: float = 0.8) -> list[Box]:
    """
    Non-max suppression over boxes using score.
    """
    boxes = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[Box] = []
    for b in boxes:
        if all(_box_iou(b, k) < iou_thresh for k in kept):
            kept.append(b)
    return kept


def _nms_instances(instances: list[Instance], iou_thresh: float = 0.8) -> list[Instance]:
    instances = sorted(instances, key=lambda it: it.box.score, reverse=True)
    kept: list[Instance] = []
    for it in instances:
        if all(_box_iou(it.box, k.box) < iou_thresh for k in kept):
            kept.append(it)
    return kept


def render_instances(
    *,
    image_path: str | Path,
    instances: list[Instance],
    out_overlay_path: str | Path,
    out_instance_mask_path: str | Path,
    alpha: float = 0.45,
) -> None:
    """
    Writes two reference images:
    - overlay PNG: masks (colored) + boxes drawn over the image
    - instance mask PNG: each instance is a unique color (no background)
    """
    import numpy as np  # type: ignore
    from PIL import Image, ImageDraw  # type: ignore

    p = Path(image_path)
    img = Image.open(p).convert("RGB")
    w, h = img.size

    overlay = img.copy()
    overlay_rgba = overlay.convert("RGBA")
    base_rgba = img.convert("RGBA")
    draw = ImageDraw.Draw(overlay_rgba)

    inst_mask = Image.new("RGB", (w, h), (0, 0, 0))
    inst_arr = np.array(inst_mask)

    # deterministic palette (cycled)
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (255, 128, 0),
        (128, 0, 255),
        (0, 128, 255),
        (128, 255, 0),
    ]

    for i, inst in enumerate(instances):
        color = palette[i % len(palette)]
        m = _mask_to_bool_2d(inst.mask)
        if m is None:
            continue
        if m.shape[0] != h or m.shape[1] != w:
            continue

        # paint instance mask
        inst_arr[m] = color

        # paint semi-transparent mask on overlay
        mask_img = Image.fromarray((m.astype("uint8") * int(255 * alpha)))
        color_layer = Image.new("RGBA", (w, h), color + (0,))
        color_layer.putalpha(mask_img)
        overlay_rgba = Image.alpha_composite(overlay_rgba, color_layer)
        draw = ImageDraw.Draw(overlay_rgba)

        # draw box
        b = inst.box
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color + (255,), width=3)
        draw.text((b.x1 + 3, b.y1 + 3), f"{b.score:.2f}", fill=color + (255,))

    inst_mask_out = Image.fromarray(inst_arr)

    out_overlay_path = Path(out_overlay_path)
    out_overlay_path.parent.mkdir(parents=True, exist_ok=True)
    out_instance_mask_path = Path(out_instance_mask_path)
    out_instance_mask_path.parent.mkdir(parents=True, exist_ok=True)

    # Blend base + overlay for final overlay image
    final = Image.alpha_composite(base_rgba, overlay_rgba).convert("RGB")
    final.save(out_overlay_path)
    inst_mask_out.save(out_instance_mask_path)


class Sam3Segmenter:
    """
    SAM3 segmentation wrapper using the `sam3` Python package API.

    We prompt SAM3 with *text* (e.g., the class name) and return masks + boxes + scores.
    """

    def __init__(self, *, device: str = "cpu") -> None:
        # Lazy import so the repo can be used without sam3 installed.
        import torch  # type: ignore
        from sam3.model_builder import build_sam3_image_model  # type: ignore
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore

        self.device = device
        self._torch = torch
        self.model = build_sam3_image_model()
        # Best-effort move to device if supported
        try:
            self.model.to(device)
        except Exception:
            pass
        try:
            self.model.eval()
        except Exception:
            pass
        self.processor = Sam3Processor(self.model)

    def segment_to_instances(
        self,
        *,
        image_path: str | Path,
        min_area: int = 256,
        min_score: float = 0.0,
        box_nms_iou: float = 0.85,
        text_prompt: str,
    ) -> list[Instance]:
        """
        Returns instance masks + boxes for an image.
        """
        from PIL import Image  # type: ignore

        p = Path(image_path)
        img = Image.open(p).convert("RGB")
        # SAM3 processor maintains an internal state per-image
        state = self.processor.set_image(img)
        output = self.processor.set_text_prompt(state=state, prompt=text_prompt)

        masks = output.get("masks")
        boxes = output.get("boxes")
        scores = output.get("scores")

        # Normalize to lists
        if masks is None or boxes is None or scores is None:
            return []

        instances: list[Instance] = []
        try:
            # Convert outputs to CPU-backed containers so numpy ops don't crash on cuda tensors.
            masks = list(masks)
            boxes = list(boxes)
            scores = list(scores)
            n = min(len(masks), len(boxes), len(scores))
        except Exception:
            return []

        for i in range(n):
            s_i = scores[i]
            try:
                score = float(_to_cpu_numpy(s_i).reshape(-1)[0])
            except Exception:
                score = float(s_i)
            if score < float(min_score):
                continue

            m = masks[i]
            bb = boxes[i]
            # Expect xyxy-ish; fallback to bbox-from-mask if needed
            x1 = y1 = x2 = y2 = None
            if isinstance(bb, (list, tuple)) and len(bb) >= 4:
                x1, y1, x2, y2 = bb[0], bb[1], bb[2], bb[3]
            else:
                # maybe torch tensor / numpy array
                try:
                    arr = _to_cpu_numpy(bb).reshape(-1)
                    if arr.shape[0] >= 4:
                        x1, y1, x2, y2 = arr[0], arr[1], arr[2], arr[3]
                except Exception:
                    pass
            if all(isinstance(v, (int, float)) for v in [x1, y1, x2, y2]):
                bx = Box(
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    score=score,
                    area=int(max(0, int(x2) - int(x1)) * max(0, int(y2) - int(y1))),
                )
            else:
                bb2 = _bbox_from_mask(m)
                if not bb2:
                    continue
                ax1, ay1, ax2, ay2 = bb2
                bx = Box(x1=ax1, y1=ay1, x2=ax2, y2=ay2, score=score, area=_area_from_mask(m))

            # Prefer mask-derived area if we have a mask
            try:
                area = _area_from_mask(m)
                bx = Box(x1=bx.x1, y1=bx.y1, x2=bx.x2, y2=bx.y2, score=bx.score, area=area)
            except Exception:
                pass

            if bx.area < int(min_area):
                continue
            instances.append(Instance(box=bx, mask=m))

        if not instances:
            return []
        return _nms_instances(instances, iou_thresh=float(box_nms_iou))

    def segment_all_classes(
        self,
        *,
        image_path: str | Path,
        classes: list[tuple[str, str]],  # (class_id, class_name)
        prompt_template: str = "{name}",
        min_area: int = 256,
        min_score: float = 0.0,
        box_nms_iou: float = 0.85,
        per_class_nms_iou: float | None = None,
    ) -> list[Instance]:
        """
        Runs SAM3 over ALL class prompts for a single image and returns labeled instances.

        Notes:
        - We call processor.set_image(image) once, then iterate prompts.
        - NMS is applied per class (optional) and then globally (box_nms_iou).
        """
        from PIL import Image  # type: ignore

        p = Path(image_path)
        img = Image.open(p).convert("RGB")
        state = self.processor.set_image(img)

        all_instances: list[Instance] = []
        for class_id, class_name in classes:
            prompt = prompt_template.format(name=class_name, class_id=class_id)
            output = self.processor.set_text_prompt(state=state, prompt=prompt)
            masks = output.get("masks")
            boxes = output.get("boxes")
            scores = output.get("scores")
            if masks is None or boxes is None or scores is None:
                continue

            try:
                masks = list(masks)
                boxes = list(boxes)
                scores = list(scores)
                n = min(len(masks), len(boxes), len(scores))
            except Exception:
                continue

            inst: list[Instance] = []
            for i in range(n):
                s_i = scores[i]
                try:
                    score = float(_to_cpu_numpy(s_i).reshape(-1)[0])
                except Exception:
                    score = float(s_i)
                if score < float(min_score):
                    continue

                m = masks[i]
                bb = boxes[i]
                x1 = y1 = x2 = y2 = None
                if isinstance(bb, (list, tuple)) and len(bb) >= 4:
                    x1, y1, x2, y2 = bb[0], bb[1], bb[2], bb[3]
                else:
                    try:
                        arr = _to_cpu_numpy(bb).reshape(-1)
                        if arr.shape[0] >= 4:
                            x1, y1, x2, y2 = arr[0], arr[1], arr[2], arr[3]
                    except Exception:
                        pass

                if all(isinstance(v, (int, float)) for v in [x1, y1, x2, y2]):
                    bx = Box(
                        x1=int(x1),
                        y1=int(y1),
                        x2=int(x2),
                        y2=int(y2),
                        score=score,
                        area=int(max(0, int(x2) - int(x1)) * max(0, int(y2) - int(y1))),
                    )
                else:
                    bb2 = _bbox_from_mask(m)
                    if not bb2:
                        continue
                    ax1, ay1, ax2, ay2 = bb2
                    bx = Box(x1=ax1, y1=ay1, x2=ax2, y2=ay2, score=score, area=_area_from_mask(m))

                try:
                    area = _area_from_mask(m)
                    bx = Box(x1=bx.x1, y1=bx.y1, x2=bx.x2, y2=bx.y2, score=bx.score, area=area)
                except Exception:
                    pass

                if bx.area < int(min_area):
                    continue
                inst.append(Instance(box=bx, mask=m, class_id=class_id, class_name=class_name))

            if inst and per_class_nms_iou is not None:
                inst = _nms_instances(inst, iou_thresh=float(per_class_nms_iou))

            all_instances.extend(inst)

        if not all_instances:
            return []
        return _nms_instances(all_instances, iou_thresh=float(box_nms_iou))

    def segment_to_boxes(self, **kwargs) -> list[Box]:
        """
        Back-compat helper: return just boxes.
        """
        inst = self.segment_to_instances(**kwargs)
        return [i.box for i in inst]


