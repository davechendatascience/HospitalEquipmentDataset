from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from hosp_equip_dataset.ward_scene_layout import CameraIntrinsics, default_item_dimension_priors, generate_layout_from_image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, required=True, help="Path to empty-room background image.")
    ap.add_argument("--out-dir", type=str, default="data/ward_scene_layout_demo")
    ap.add_argument(
        "--counts-json",
        type=str,
        default=None,
        help='JSON dict of class_id -> [min,max]. Example: \'{"hospital_beds":[1,2],"waste_bins":[0,1]}\'',
    )
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    if args.counts_json:
        raw = json.loads(args.counts_json)
        ranges = {k: (int(v[0]), int(v[1])) for k, v in raw.items()}
    else:
        ranges = {
            "hospital_beds": (0, 2),
            "bedside_lockers_cabinets": (0, 1),
            "overbed_tables": (0, 1),
            "iv_stands_poles": (0, 1),
            "kidney_trays": (0, 1),
            "waste_bins": (0, 1),
            "patient_monitors": (0, 2),
            "privacy_screens_curtains": (0, 1),
        }

    res = generate_layout_from_image(
        img,
        item_count_ranges=ranges,
        intrinsics=CameraIntrinsics.approx_from_image(img.width, img.height),
        depth_map=None,
        priors=default_item_dimension_priors(),
        seed=int(args.seed),
        allow_partial_out_of_view=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay = res.render_overlay()
    overlay_path = out_dir / "overlay.png"
    overlay.save(overlay_path)
    (out_dir / "layout.json").write_text(res.to_json(), encoding="utf-8")

    print(f"Saved overlay: {overlay_path}")
    print(f"Saved layout:  {out_dir / 'layout.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


