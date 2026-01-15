from __future__ import annotations

"""
Ward scene layout generator (core module).

Designed to be imported from Colab:

```python
from PIL import Image
from hosp_equip_dataset.ward_scene_layout import (
    CameraIntrinsics,
    generate_layout_from_image,
    default_item_dimension_priors,
)

img = Image.open("room.jpg").convert("RGB")
counts = {
  "hospital_beds": (0, 2),
  "bedside_lockers_cabinets": (0, 1),
  "iv_stands_poles": (0, 1),
  "kidney_trays": (0, 1),
  "waste_bins": (0, 1),
  "patient_monitors": (0, 2),
}

res = generate_layout_from_image(
    img,
    item_count_ranges=counts,
    intrinsics=CameraIntrinsics.approx_from_image(img.width, img.height),
    depth_map=None,  # in Colab: pass UniDepth v2 depth here
    priors=default_item_dimension_priors(),
    allow_partial_out_of_view=True,
)

overlay = res.render_overlay()
overlay.save("layout_overlay.png")
print(res.to_json_dict())
```

Notes:
- This is a pragmatic v0: a constraint *sampler* with lightweight rejection + score-ordering.
- UniDepth v2 is treated as a pluggable dependency: pass `depth_map` in directly in Colab.
"""

import json
import math
import random
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SupportType = Literal["floor", "wall", "ceiling", "on_top_of", "inside"]


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @staticmethod
    def approx_from_image(width: int, height: int) -> "CameraIntrinsics":
        # Heuristic intrinsics (good enough for visualization + relative ordering)
        f = 1.2 * max(width, height)
        return CameraIntrinsics(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0)


@dataclass(frozen=True)
class RoomFrame:
    """
    Coarse room frame in a camera-facing coordinate system:
    - X: right
    - Y: up
    - Z: forward
    """

    width_m: float
    depth_m: float
    height_m: float
    # Uncertainty scale used when sampling sizes/positions
    sigma_m: float


@dataclass(frozen=True)
class DimPrior:
    """Nominal real-world dimensions (meters) with uncertainty (sigma, meters)."""

    w: float
    h: float
    d: float
    sigma: float = 0.05

    def sample(self, rng: random.Random) -> tuple[float, float, float]:
        # sample within ±2*sigma, clipped at small positive min
        def s(mu: float) -> float:
            return max(0.05, rng.uniform(mu - 2 * self.sigma, mu + 2 * self.sigma))

        return (s(self.w), s(self.h), s(self.d))


@dataclass
class Box3D:
    """
    Axis-aligned 3D box with an optional yaw rotation around Y.
    Defined by center + size in meters.
    """

    cx: float
    cy: float
    cz: float
    w: float
    h: float
    d: float
    yaw_rad: float = 0.0

    def corners(self) -> np.ndarray:
        # 8 corners in local frame
        dx = self.w / 2.0
        dy = self.h / 2.0
        dz = self.d / 2.0
        pts = np.array(
            [
                [-dx, -dy, -dz],
                [dx, -dy, -dz],
                [dx, -dy, dz],
                [-dx, -dy, dz],
                [-dx, dy, -dz],
                [dx, dy, -dz],
                [dx, dy, dz],
                [-dx, dy, dz],
            ],
            dtype=np.float32,
        )
        # yaw rotation around Y
        if abs(self.yaw_rad) > 1e-6:
            c = math.cos(self.yaw_rad)
            s = math.sin(self.yaw_rad)
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
            pts = pts @ R.T
        pts[:, 0] += self.cx
        pts[:, 1] += self.cy
        pts[:, 2] += self.cz
        return pts

    def aabb_xz(self) -> tuple[float, float, float, float]:
        pts = self.corners()
        x1 = float(np.min(pts[:, 0]))
        x2 = float(np.max(pts[:, 0]))
        z1 = float(np.min(pts[:, 2]))
        z2 = float(np.max(pts[:, 2]))
        return x1, z1, x2, z2


@dataclass
class PlacedInstance:
    instance_id: int
    class_id: str
    support: SupportType
    support_target_id: int | None
    score: float
    box3d: Box3D
    bbox2d_xyxy: tuple[float, float, float, float]
    z_order: int


@dataclass
class LayoutResult:
    image: Image.Image
    room: RoomFrame
    intrinsics: CameraIntrinsics
    instances: list[PlacedInstance]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "image_size": {"width": self.image.width, "height": self.image.height},
            "room": {
                "width_m": self.room.width_m,
                "depth_m": self.room.depth_m,
                "height_m": self.room.height_m,
                "sigma_m": self.room.sigma_m,
            },
            "intrinsics": {
                "fx": self.intrinsics.fx,
                "fy": self.intrinsics.fy,
                "cx": self.intrinsics.cx,
                "cy": self.intrinsics.cy,
            },
            "instances": [
                {
                    "instance_id": it.instance_id,
                    "class_id": it.class_id,
                    "support": it.support,
                    "support_target_id": it.support_target_id,
                    "score": it.score,
                    "box3d": {
                        "center": [it.box3d.cx, it.box3d.cy, it.box3d.cz],
                        "size": [it.box3d.w, it.box3d.h, it.box3d.d],
                        "yaw_rad": it.box3d.yaw_rad,
                    },
                    "bbox2d_xyxy": list(map(float, it.bbox2d_xyxy)),
                    "z_order": it.z_order,
                }
                for it in self.instances
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict(), indent=2)

    def render_overlay(self, alpha: float = 0.0) -> Image.Image:
        """
        Draw 2D projected boxes with labels + z-order.
        alpha is reserved for future mask overlays; for now boxes only.
        """
        img = self.image.copy()
        dr = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None

        for it in sorted(self.instances, key=lambda x: x.z_order):
            x1, y1, x2, y2 = it.bbox2d_xyxy
            color = _palette_for_name(it.class_id)
            dr.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{it.instance_id}:{it.class_id} z={it.z_order}"
            if font is not None:
                dr.text((x1 + 2, y1 + 2), label, fill=color, font=font)
            else:
                dr.text((x1 + 2, y1 + 2), label, fill=color)
        return img


def _palette_for_name(name: str) -> tuple[int, int, int]:
    # deterministic bright-ish palette
    s = sum((i + 1) * ord(c) for i, c in enumerate(name)) % 255
    return (int((s * 3) % 255), int((s * 7) % 255), int((s * 11) % 255))


def default_item_dimension_priors() -> dict[str, DimPrior]:
    """
    Starter priors (meters). These are intentionally coarse; refine over time.
    """
    return {
        "hospital_beds": DimPrior(w=2.2, h=1.0, d=1.0, sigma=0.15),
        "bedside_lockers_cabinets": DimPrior(w=0.5, h=0.9, d=0.5, sigma=0.10),
        "overbed_tables": DimPrior(w=0.8, h=0.9, d=0.4, sigma=0.10),
        "iv_stands_poles": DimPrior(w=0.5, h=1.8, d=0.5, sigma=0.10),
        "privacy_screens_curtains": DimPrior(w=2.0, h=2.2, d=0.2, sigma=0.20),
        "patient_monitors": DimPrior(w=0.4, h=0.35, d=0.2, sigma=0.05),
        "kidney_trays": DimPrior(w=0.35, h=0.08, d=0.25, sigma=0.03),
        "waste_bins": DimPrior(w=0.35, h=0.6, d=0.35, sigma=0.05),
        # fallback for unknown classes will be handled
    }


def estimate_room_from_depth(
    depth_map: np.ndarray | None,
    intrinsics: CameraIntrinsics,
    width_px: int,
    height_px: int,
    rng: random.Random,
    sigma_m: float = 0.3,
    depth_convention: Literal["auto", "depth", "inverse_depth"] = "auto",
) -> RoomFrame:
    """
    Coarse room dimension estimator.

    v0 behavior:
    - If depth_map is provided: use robust percentiles to estimate room depth range.
    - Otherwise: choose conservative defaults.

    This is *not* a full plane-fitting layout recovery; the intended Colab version can
    replace this with a UniDepth-v2 + plane fitting pipeline.
    """
    if depth_map is None:
        # Conservative defaults (meters)
        return RoomFrame(width_m=6.0, depth_m=8.0, height_m=2.8, sigma_m=float(sigma_m))

    d = depth_map.astype(np.float32)
    d = d[np.isfinite(d)]
    if d.size < 1000:
        return RoomFrame(width_m=6.0, depth_m=8.0, height_m=2.8, sigma_m=float(sigma_m))

    # UniDepth outputs metric depth, but some pipelines normalize/invert it.
    # Heuristic: if the *top* of the image has consistently smaller values than the bottom,
    # we treat the map as "inverse depth" (larger => closer) and invert it for geometry.
    if depth_convention == "auto":
        dm = depth_map.astype(np.float32)
        H = dm.shape[0]
        top = dm[: max(1, H // 5)]
        bot = dm[max(0, H - H // 5) :]
        top_med = float(np.nanmedian(top))
        bot_med = float(np.nanmedian(bot))
        depth_convention = "inverse_depth" if top_med < bot_med else "depth"

    if depth_convention == "inverse_depth":
        d = 1.0 / np.clip(d, 1e-6, None)

    near = float(np.percentile(d, 5))
    far = float(np.percentile(d, 95))
    depth_m = max(3.0, min(20.0, far - near))

    # Heuristic width/height from depth and FOV-ish intrinsics
    # approximate horizontal FOV from fx and image width
    fov_x = 2.0 * math.atan(width_px / (2.0 * intrinsics.fx))
    # width at mid depth
    z_mid = max(1.0, (near + far) / 2.0)
    width_m = max(3.0, min(20.0, 2.0 * z_mid * math.tan(fov_x / 2.0)))
    height_m = 2.6 + rng.uniform(-0.3, 0.4)

    # Add uncertainty margin (sigma)
    width_m = max(3.0, width_m + rng.uniform(-2 * sigma_m, 2 * sigma_m))
    depth_m = max(3.0, depth_m + rng.uniform(-2 * sigma_m, 2 * sigma_m))
    height_m = max(2.2, height_m + rng.uniform(-sigma_m, sigma_m))
    return RoomFrame(width_m=float(width_m), depth_m=float(depth_m), height_m=float(height_m), sigma_m=float(sigma_m))


def project_points(points_xyz: np.ndarray, K: CameraIntrinsics) -> np.ndarray:
    """
    Project Nx3 points into image pixels using pinhole model.
    Returns Nx2 float32.
    """
    x = points_xyz[:, 0]
    y = points_xyz[:, 1]
    z = np.clip(points_xyz[:, 2], 1e-3, None)
    u = K.fx * (x / z) + K.cx
    # Camera convention: x right, y down, z forward -> image v increases downward.
    v = K.fy * (y / z) + K.cy
    return np.stack([u, v], axis=1).astype(np.float32)


def bbox_from_projected(uv: np.ndarray) -> tuple[float, float, float, float]:
    x1 = float(np.min(uv[:, 0]))
    y1 = float(np.min(uv[:, 1]))
    x2 = float(np.max(uv[:, 0]))
    y2 = float(np.max(uv[:, 1]))
    return x1, y1, x2, y2


def _aabb_overlap_2d(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, az1, ax2, az2 = a
    bx1, bz1, bx2, bz2 = b
    ix1 = max(ax1, bx1)
    iz1 = max(az1, bz1)
    ix2 = min(ax2, bx2)
    iz2 = min(az2, bz2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iz2 - iz1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, az2 - az1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, bz2 - bz1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0 else 0.0


def generate_layout_from_image(
    image: Image.Image,
    item_count_ranges: dict[str, tuple[int, int]],
    intrinsics: CameraIntrinsics | None = None,
    depth_map: np.ndarray | None = None,
    priors: dict[str, DimPrior] | None = None,
    seed: int = 1337,
    allow_partial_out_of_view: bool = True,
    max_attempts: int = 5000,
) -> LayoutResult:
    """
    Main entry point: generate a 3D layout, project it back to 2D, and return a LayoutResult.

    Constraints (v0):
    - Most items are floor-attached (cy = h/2).
    - Curtains can be ceiling-attached (cy = room.height - h/2).
    - Monitors can be wall-mounted OR placed on top of a table/cabinet/bed (heuristic).
    - Collision avoidance in XZ via AABB overlap threshold.

    Out-of-view allowed:
    - If allow_partial_out_of_view=True, objects can be placed slightly outside room extents
      (and their projected bbox may exceed image bounds). This is useful for partial visibility.
    """
    rng = random.Random(seed)
    W, H = image.width, image.height
    if intrinsics is None:
        intrinsics = CameraIntrinsics.approx_from_image(W, H)
    if priors is None:
        priors = default_item_dimension_priors()

    room = estimate_room_from_depth(depth_map, intrinsics, W, H, rng=rng, sigma_m=0.3)

    # Sample counts per class
    requested: list[str] = []
    for cid, (mn, mx) in item_count_ranges.items():
        mn_i = int(mn)
        mx_i = int(mx)
        if mx_i < mn_i:
            mx_i = mn_i
        n = rng.randint(mn_i, mx_i)
        requested.extend([cid] * n)

    # Placement order: big structural first
    big_first = [
        "privacy_screens_curtains",
        "hospital_beds",
        "bedside_lockers_cabinets",
        "overbed_tables",
        "patient_trolleys_stretchers",
        "wheelchairs",
    ]
    requested.sort(key=lambda c: (big_first.index(c) if c in big_first else 999, c))

    placed: list[PlacedInstance] = []
    next_id = 1

    # Room bounds in XZ: center at (0, z_mid), camera at origin looking +Z.
    # We'll place objects in Z ∈ [z_near, z_far] where z_near is a safe distance.
    z_near = 1.5
    z_far = z_near + room.depth_m
    x_min = -room.width_m / 2.0
    x_max = room.width_m / 2.0
    pad = room.sigma_m * 2.0 if allow_partial_out_of_view else 0.0

    def prior_for(cid: str) -> DimPrior:
        return priors.get(cid, DimPrior(w=0.6, h=0.8, d=0.6, sigma=0.15))

    # Approx camera height above floor in meters (used to place floor/ceiling relative to camera)
    cam_h = 1.5

    def propose_box3d(cid: str, support: SupportType, support_target: PlacedInstance | None) -> Box3D:
        w_m, h_m, d_m = prior_for(cid).sample(rng)
        yaw = 0.0
        if cid in {"hospital_beds", "overbed_tables", "bedside_lockers_cabinets"}:
            yaw = rng.choice([0.0, math.pi / 2.0])
        if support == "floor":
            cx = rng.uniform(x_min - pad, x_max + pad)
            cz = rng.uniform(z_near - pad, z_far + pad)
            # y is down in camera coords; floor is at y=cam_h, so object center is above floor.
            cy = cam_h - h_m / 2.0
            return Box3D(cx=cx, cy=cy, cz=cz, w=w_m, h=h_m, d=d_m, yaw_rad=yaw)
        if support == "ceiling":
            cx = rng.uniform(x_min - pad, x_max + pad)
            cz = rng.uniform(z_near - pad, z_far + pad)
            # ceiling is at y=cam_h-room.height; object center is below ceiling.
            cy = (cam_h - room.height_m) + h_m / 2.0
            return Box3D(cx=cx, cy=cy, cz=cz, w=w_m, h=h_m, d=d_m, yaw_rad=yaw)
        if support == "wall":
            # Place near far wall (back wall)
            cx = rng.uniform(x_min - pad, x_max + pad)
            cz = (z_far + pad) - d_m / 2.0
            # wall-mounted: keep within [~0.2m below ceiling, ~0.3m above floor] in camera coords
            y_min = (cam_h - room.height_m) + 0.2
            y_max = cam_h - 0.3
            cy = rng.uniform(y_min, y_max)
            return Box3D(cx=cx, cy=cy, cz=cz, w=w_m, h=h_m, d=d_m, yaw_rad=yaw)
        if support == "on_top_of" and support_target is not None:
            # Place on top surface of target: align z/x roughly within target footprint
            t = support_target.box3d
            cx = rng.uniform(t.cx - t.w / 2.5, t.cx + t.w / 2.5)
            cz = rng.uniform(t.cz - t.d / 2.5, t.cz + t.d / 2.5)
            # "On top of" means above target -> smaller y (since y down)
            cy = t.cy - t.h / 2.0 - h_m / 2.0
            return Box3D(cx=cx, cy=cy, cz=cz, w=w_m, h=h_m, d=d_m, yaw_rad=yaw)
        # fallback
        return propose_box3d(cid, "floor", None)

    def choose_support(cid: str) -> tuple[SupportType, PlacedInstance | None]:
        if cid in {"privacy_screens_curtains"}:
            return "ceiling", None
        if cid in {"patient_monitors"}:
            # Heuristic: mount on wall if no good table/bed exists; else on_top_of.
            supports = [p for p in placed if p.class_id in {"hospital_beds", "overbed_tables", "bedside_lockers_cabinets"}]
            if supports and rng.random() < 0.7:
                return "on_top_of", rng.choice(supports)
            return "wall", None
        if cid in {"kidney_trays", "thermometer", "glucometer", "pulse_oximeter"}:
            supports = [p for p in placed if p.class_id in {"overbed_tables", "bedside_lockers_cabinets"}]
            if supports:
                return "on_top_of", rng.choice(supports)
            return "floor", None
        # default
        return "floor", None

    # Simple collision: avoid large overlaps in XZ among floor/ceiling attached bulky items.
    def is_collision(new_box: Box3D, new_cid: str) -> bool:
        new_aabb = new_box.aabb_xz()
        for p in placed:
            # only compare against things with similar support plane for now
            if p.support not in {"floor", "ceiling"}:
                continue
            if new_cid in {"kidney_trays", "thermometer", "glucometer", "pulse_oximeter"}:
                # small items allowed to overlap; they typically go on top of something
                continue
            if _aabb_overlap_2d(new_aabb, p.box3d.aabb_xz()) > 0.15:
                return True
        return False

    # Place items with rejection sampling
    for cid in requested:
        support, target = choose_support(cid)
        for _ in range(max_attempts):
            b3 = propose_box3d(cid, support, target)
            if support in {"floor", "ceiling"} and is_collision(b3, cid):
                continue

            uv = project_points(b3.corners(), intrinsics)
            x1, y1, x2, y2 = bbox_from_projected(uv)
            # Allow partial out-of-view by not clamping; but reject if completely off-screen
            if (x2 < 0) or (y2 < 0) or (x1 > W) or (y1 > H):
                continue

            # Score heuristic: closer to center and closer to camera are slightly preferred
            score = 1.0 / (1.0 + abs(b3.cx) + 0.2 * abs(b3.cz - (z_near + z_far) / 2.0))

            # z_order: far first, near last (paint near on top)
            z_order = int(1000 * b3.cz)

            placed.append(
                PlacedInstance(
                    instance_id=next_id,
                    class_id=cid,
                    support=support,
                    support_target_id=target.instance_id if target else None,
                    score=float(score),
                    box3d=b3,
                    bbox2d_xyxy=(x1, y1, x2, y2),
                    z_order=z_order,
                )
            )
            next_id += 1
            break

    # Normalize z_order to a compact 0..N-1 ordering
    placed_sorted = sorted(placed, key=lambda x: x.z_order, reverse=True)  # far first
    for i, it in enumerate(placed_sorted):
        it.z_order = i

    return LayoutResult(image=image, room=room, intrinsics=intrinsics, instances=placed_sorted)


