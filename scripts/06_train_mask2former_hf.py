from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _rgb_to_id(rgb):
    # rgb: (H,W,3) uint8
    import numpy as np

    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return r + 256 * g + 256 * 256 * b


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resize_pad(img, id_map, size: int):
    """
    Resize keeping aspect ratio (longest edge -> size), then pad to (size,size).
    Padding values:
    - image: 0
    - id_map: 0 (VOID)
    Returns: image_np (H,W,3 uint8), id_np (H,W int32), pixel_mask (H,W uint8)
    """
    import numpy as np
    from PIL import Image

    w, h = img.size
    scale = float(size) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    img_r = img.resize((new_w, new_h), resample=Image.BILINEAR)
    id_r = Image.fromarray(id_map.astype("int32"), mode="I").resize((new_w, new_h), resample=Image.NEAREST)

    canvas_img = np.zeros((size, size, 3), dtype=np.uint8)
    canvas_id = np.zeros((size, size), dtype=np.int32)
    pixel_mask = np.zeros((size, size), dtype=np.uint8)

    img_np = np.array(img_r, dtype=np.uint8)
    id_np = np.array(id_r, dtype=np.int32)

    canvas_img[:new_h, :new_w] = img_np
    canvas_id[:new_h, :new_w] = id_np
    pixel_mask[:new_h, :new_w] = 1
    return canvas_img, canvas_id, pixel_mask


@dataclass
class Sample:
    pixel_values: Any
    pixel_mask: Any
    mask_labels: Any
    class_labels: Any


class CocoPanopticWeakDataset:
    def __init__(
        self,
        data_dir: str,
        split: str,
        size: int,
        image_mean,
        image_std,
        rescale_factor: float | None,
        supervise_background: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.size = int(size)
        self.image_mean = image_mean
        self.image_std = image_std
        self.rescale_factor = rescale_factor
        self.supervise_background = supervise_background

        ann_path = self.data_dir / "annotations" / f"panoptic_{split}.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing {ann_path}. Run scripts/05_export_weak_panoptic_coco.py first.")

        payload = _load_json(ann_path)
        self.images = payload["images"]
        self.anns = {a["image_id"]: a for a in payload["annotations"]}
        self.categories = payload["categories"]

        # category_id in json is already 1..K; convert to contiguous 0..K-1
        cat_ids = sorted([c["id"] for c in self.categories])
        self.cat_to_contig = {cid: i for i, cid in enumerate(cat_ids)}
        self.num_labels = len(cat_ids)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int) -> Sample:
        import numpy as np
        import torch
        from PIL import Image

        img_info = self.images[idx]
        image_id = img_info["id"]
        ann = self.anns.get(image_id)
        if ann is None:
            raise KeyError(f"Missing annotation for image_id={image_id}")

        img_path = self.data_dir / "images" / self.split / img_info["file_name"]
        pan_path = self.data_dir / "panoptic" / self.split / ann["file_name"]
        img = Image.open(img_path).convert("RGB")
        pan_rgb = np.array(Image.open(pan_path).convert("RGB"), dtype=np.uint8)
        id_map = _rgb_to_id(pan_rgb)

        # Resize/pad together so ids stay aligned with pixels
        img_np, id_np, pixel_mask_np = _resize_pad(img, id_map, self.size)

        # Build per-instance masks from segments_info
        mask_list = []
        class_list = []
        for s in ann["segments_info"]:
            sid = int(s["id"])
            cid = int(s["category_id"])
            m = (id_np == sid)
            if not m.any():
                continue
            # Mask2Former loss uses grid_sample; masks must be float on GPU (Byte not supported).
            mask_list.append(torch.from_numpy(m.astype(np.float32)))
            # If supervising background explicitly, shift equipment labels by +1 (background is 0).
            eq = self.cat_to_contig[cid]
            class_list.append(int(eq + 1) if self.supervise_background else int(eq))

        if not mask_list:
            # Should be rare (export skips empty), but handle gracefully
            mask_labels = torch.zeros((0, self.size, self.size), dtype=torch.float32)
            class_labels = torch.zeros((0,), dtype=torch.int64)
        else:
            mask_labels = torch.stack(mask_list, dim=0)  # (N,H,W) float32
            class_labels = torch.tensor(class_list, dtype=torch.int64)

        pixel_mask = torch.from_numpy(pixel_mask_np.astype(np.uint8))  # (H,W)

        # Optional: add explicit background mask (valid region minus union of all instances)
        if self.supervise_background:
            if mask_labels.numel() == 0:
                union = torch.zeros((self.size, self.size), dtype=torch.bool)
            else:
                union = (mask_labels > 0.5).any(dim=0)
            valid = pixel_mask > 0
            bg = (valid & (~union)).to(torch.float32)
            # Prepend background instance (label 0)
            mask_labels = torch.cat([bg.unsqueeze(0), mask_labels], dim=0)
            class_labels = torch.cat([torch.tensor([0], dtype=torch.int64), class_labels], dim=0)

        # Normalize like Mask2FormerImageProcessor would (but without re-loading processor per sample)
        pv = torch.from_numpy(img_np).permute(2, 0, 1).contiguous().float()  # (3,H,W), 0..255
        if self.rescale_factor is not None:
            pv = pv * float(self.rescale_factor)
        mean = torch.tensor(self.image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32).view(3, 1, 1)
        pixel_values = (pv - mean) / std

        return Sample(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            mask_labels=mask_labels,
            class_labels=class_labels,
        )


def _collate(batch: list[Sample]):
    import torch

    pixel_values = torch.stack([b.pixel_values for b in batch], dim=0)
    pixel_mask = torch.stack([b.pixel_mask for b in batch], dim=0)
    mask_labels = [b.mask_labels for b in batch]
    class_labels = [b.class_labels for b in batch]
    return {"pixel_values": pixel_values, "pixel_mask": pixel_mask, "mask_labels": mask_labels, "class_labels": class_labels}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data/weak_panoptic_coco")
    ap.add_argument("--items-md", type=str, default="hospitalWardItems.md", help="Used to set id2label/label2id.")
    ap.add_argument("--model-id", type=str, default="facebook/mask2former-swin-base-coco-panoptic")
    ap.add_argument("--local-files-only", action="store_true", help="Do not download model weights (HF cache only).")
    ap.add_argument("--download-only", action="store_true", help="Download/load model + processor and exit.")
    ap.add_argument("--output-dir", type=str, default="runs/mask2former_weak_panoptic")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument(
        "--supervise-background",
        action="store_true",
        help="If set, add a background mask (complement of union of instances within valid pixels) and train with an explicit background label.",
    )
    ap.add_argument(
        "--freeze-mode",
        type=str,
        default="none",
        choices=["none", "class_only", "class_and_mask_decoder"],
        help="Freeze strategy for finetuning. 'class_only' trains only class_predictor. "
        "'class_and_mask_decoder' trains class_predictor + transformer mask decoder.",
    )
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--size", type=int, default=640, help="Square resize+pad size.")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None, help="Optional cap for quick smoke tests.")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
    from tqdm import tqdm

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine dataset label set (contiguous ids 0..K-1) from hospitalWardItems.md
    from hosp_equip_dataset.ward_items import load_classes_from_markdown

    classes = load_classes_from_markdown(args.items_md)
    if args.supervise_background:
        # label 0 is background, equipment labels are 1..K
        id2label = {0: "background"}
        for i, c in enumerate(classes):
            id2label[i + 1] = c.class_id
        label2id = {v: k for k, v in id2label.items()}
        num_labels = len(classes) + 1
    else:
        id2label = {i: c.class_id for i, c in enumerate(classes)}
        label2id = {v: k for k, v in id2label.items()}
        num_labels = len(id2label)

    # Ensure processor/model can be loaded (downloads if needed unless --local-files-only)
    try:
        processor = Mask2FormerImageProcessor.from_pretrained(args.model_id, local_files_only=args.local_files_only)
        config = Mask2FormerConfig.from_pretrained(args.model_id, local_files_only=args.local_files_only)
        config.num_labels = num_labels
        config.id2label = id2label
        config.label2id = label2id
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            args.model_id,
            config=config,
            ignore_mismatched_sizes=True,
            local_files_only=args.local_files_only,
        )
    except OSError as e:
        if args.local_files_only:
            raise SystemExit(
                (
                    f"Model '{args.model_id}' is not in your local HF cache yet.\n"
                    "Run once WITHOUT --local-files-only (or with --download-only) to download it, then retry.\n\n"
                    f"Original error: {e}"
                )
            )
        raise
    model.to(device)
    model.train()

    # Optional freezing
    if args.freeze_mode != "none":
        for p in model.parameters():
            p.requires_grad = False

        # Always train class head
        for p in model.class_predictor.parameters():
            p.requires_grad = True

        if args.freeze_mode == "class_and_mask_decoder":
            # Train transformer decoder + mask predictor (but keep backbone/pixel encoder frozen).
            # Modules observed in HF Mask2Former:
            # - model.transformer_module.decoder
            # - model.transformer_module.decoder.mask_predictor
            for p in model.model.transformer_module.decoder.parameters():
                p.requires_grad = True
            for p in model.model.transformer_module.decoder.mask_predictor.parameters():
                p.requires_grad = True

    if args.download_only:
        processor.save_pretrained(out_dir / "processor_cache_check")
        model.save_pretrained(out_dir / "model_cache_check")
        print(f"Downloaded/loaded model+processor: {args.model_id}")
        return 0

    rescale_factor = getattr(processor, "rescale_factor", None) if getattr(processor, "do_rescale", True) else None
    train_ds = CocoPanopticWeakDataset(
        args.data_dir,
        "train",
        size=int(args.size),
        image_mean=processor.image_mean,
        image_std=processor.image_std,
        rescale_factor=rescale_factor,
        supervise_background=bool(args.supervise_background),
    )
    val_ds = CocoPanopticWeakDataset(
        args.data_dir,
        "val",
        size=int(args.size),
        image_mean=processor.image_mean,
        image_std=processor.image_std,
        rescale_factor=rescale_factor,
        supervise_background=bool(args.supervise_background),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        collate_fn=_collate,
        pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        collate_fn=_collate,
        pin_memory=device.startswith("cuda"),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise SystemExit("No trainable parameters (check --freeze-mode).")
    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.fp16 and device.startswith("cuda")))

    def run_epoch(loader, train: bool):
        if train:
            model.train()
        else:
            model.eval()
        total = 0.0
        steps = 0
        it = tqdm(loader, desc=("train" if train else "val"), leave=False)
        for batch in it:
            if args.max_steps is not None and steps >= int(args.max_steps):
                break
            pixel_values = batch["pixel_values"].to(device)
            pixel_mask = batch["pixel_mask"].to(device)
            mask_labels = [m.to(device) for m in batch["mask_labels"]]
            class_labels = [c.to(device) for c in batch["class_labels"]]

            with torch.set_grad_enabled(train):
                with torch.cuda.amp.autocast(enabled=bool(args.fp16 and device.startswith("cuda"))):
                    out = model(
                        pixel_values=pixel_values,
                        pixel_mask=pixel_mask,
                        mask_labels=mask_labels,
                        class_labels=class_labels,
                    )
                    loss = out.loss
                if train:
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()

            lv = float(loss.detach().cpu())
            total += lv
            steps += 1
            it.set_postfix(loss=f"{lv:.4f}")
        return total / max(1, steps)

    best_val = math.inf
    for epoch in range(int(args.epochs)):
        train_loss = run_epoch(train_loader, train=True)
        val_loss = run_epoch(val_loader, train=False)
        print(f"epoch {epoch+1}/{args.epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(out_dir / "best")
            processor.save_pretrained(out_dir / "best")

    model.save_pretrained(out_dir / "last")
    processor.save_pretrained(out_dir / "last")
    print(f"Saved checkpoints under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


