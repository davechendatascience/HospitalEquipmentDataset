from __future__ import annotations

import argparse

from hosp_equip_dataset.download_images import download_candidates


def main() -> int:
    """
    Stage 02: download images for internal research.

    What it does:
    - Reads candidates manifest (JSONL)
    - Downloads each image URL to data/images/{class_id}/{sha256}.{ext}
    - Appends results (or errors) to downloads manifest (JSONL) with provenance + hashes
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--candidates",
        type=str,
        default="data/manifests/candidates.jsonl",
        help="Input candidates JSONL from stage 01.",
    )
    ap.add_argument(
        "--out-images",
        type=str,
        default="data/images",
        help="Directory to store downloaded images (gitignored).",
    )
    ap.add_argument(
        "--out-manifest",
        type=str,
        default="data/manifests/downloads.jsonl",
        help="Output downloads manifest JSONL (tracked).",
    )
    ap.add_argument("--no-resume", action="store_true", help="Overwrite out manifest instead of appending.")
    ap.add_argument("--max-images", type=int, default=None, help="Stop after downloading N images.")
    ap.add_argument("--min-interval-s", type=float, default=0.5, help="Delay between downloads.")
    ap.add_argument("--timeout-s", type=float, default=30.0)
    args = ap.parse_args()

    download_candidates(
        candidates_jsonl=args.candidates,
        out_images_dir=args.out_images,
        out_manifest_jsonl=args.out_manifest,
        resume=not args.no_resume,
        max_images=args.max_images,
        min_interval_s=args.min_interval_s,
        timeout_s=args.timeout_s,
    )
    print(f"Wrote download records to {args.out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


