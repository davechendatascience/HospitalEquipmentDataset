from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def main() -> int:
    """
    Stage 04 (weak-panoptic export):

    Export a dataset suitable for training a panoptic/semantic model with IGNORE regions.

    Input:
    - data/manifests/weak_panoptic.jsonl (from scripts/03_sam3_weak_panoptic.py)

    Output:
    - data/weak_panoptic_dataset/
        images/{train,val,test}/
        panoptic_id/{train,val,test}/     (uint16 PNG: 0=VOID, 1..N instance ids)
        semantic/{train,val,test}/        (uint8 PNG: 255=IGNORE, class_index+1 where labeled)
        instances/{train,val,test}/       (JSON sidecars per image)
        classes.json                      (background + class list; includes ignore_value)
        splits.json

    Notes:
    - We do NOT supervise background by default: unlabeled pixels are 255 (IGNORE).
    - This is "weak panoptic": instances exist, but only for the assumed class per image.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default="data/manifests/weak_panoptic.jsonl")
    ap.add_argument("--out-dir", type=str, default="data/weak_panoptic_dataset")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking.")
    args = ap.parse_args()

    in_path = Path(args.manifest)
    if not in_path.exists():
        raise SystemExit(f"Missing {in_path}. Run scripts/03_sam3_weak_panoptic.py first.")

    rows = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit("No rows found in weak panoptic manifest.")

    ignore_value = 255
    # classes are derived from hospitalWardItems ordering via class_index+1 mapping
    max_idx = max(int(r.get("class_index", -1)) for r in rows if isinstance(r.get("class_index"), int))
    classes = [{"id": 0, "name": "background"}]
    idx_to_cid = {}
    for r in rows:
        ci = r.get("class_index")
        cid = r.get("class_id")
        if isinstance(ci, int) and isinstance(cid, str):
            idx_to_cid[ci] = cid
    for i in range(max_idx + 1):
        classes.append({"id": i + 1, "name": idx_to_cid.get(i, f"class_{i}")})

    out_dir = Path(args.out_dir)
    for sub in [
        "images/train",
        "images/val",
        "images/test",
        "panoptic_id/train",
        "panoptic_id/val",
        "panoptic_id/test",
        "semantic/train",
        "semantic/val",
        "semantic/test",
        "instances/train",
        "instances/val",
        "instances/test",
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

    splits = {"train": [], "val": [], "test": []}
    for split_name, split_rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        for r in split_rows:
            image_id = r.get("image_id")
            ip = r.get("image_path")
            pp = r.get("panoptic_id_path")
            sp = r.get("semantic_path")
            instp = r.get("instances_path")
            if not all(isinstance(x, str) for x in [image_id, ip, pp, sp, instp]):
                continue

            ipath = Path(ip)
            ppath = Path(pp)
            spath = Path(sp)
            instpath = Path(instp)
            if not (ipath.exists() and ppath.exists() and spath.exists() and instpath.exists()):
                continue

            img_dst = out_dir / "images" / split_name / ipath.name
            pan_dst = out_dir / "panoptic_id" / split_name / f"{image_id}.png"
            sem_dst = out_dir / "semantic" / split_name / f"{image_id}.png"
            inst_dst = out_dir / "instances" / split_name / f"{image_id}.json"
            link_or_copy(ipath, img_dst)
            link_or_copy(ppath, pan_dst)
            link_or_copy(spath, sem_dst)
            link_or_copy(instpath, inst_dst)

            splits[split_name].append(
                {"image_id": image_id, "image": str(img_dst), "panoptic_id": str(pan_dst), "semantic": str(sem_dst)}
            )

    (out_dir / "classes.json").write_text(
        json.dumps({"ignore_value": ignore_value, "classes": classes}, indent=2), encoding="utf-8"
    )
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    print(f"Exported weak-panoptic dataset to {out_dir}")
    print(f"- train: {len(splits['train'])}  val: {len(splits['val'])}  test: {len(splits['test'])}")
    print("Note: semantic labels use 255=IGNORE for unlabeled pixels (weak supervision).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


