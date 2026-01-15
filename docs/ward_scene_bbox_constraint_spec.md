# Ward Scene Synthesis: Bounding-Box Spec + Constraint Program Design

This document defines a **2D/2.5D bounding-box scene specification** and a **constraint-programming (CP) formulation** for placing hospital items into an **empty room background**. The resulting layout (a set of boxes + relations) is intended to drive **future inpainting** (paint objects into the room) while remaining physically plausible.

Core goals:
- **Plausible geometry**: objects respect gravity/support, walls, ceiling, and room bounds.
- **Composable**: supports multi-instance, multi-class scenes (e.g., 2 beds + 1 cabinet + 1 IV pole…).
- **Controllable**: easy to specify “what items” and “how many,” with constraints per class.
- **Sampler-friendly**: generates many feasible layouts for dataset creation.

Non-goals (for this spec, v0):
- Accurate 3D mesh placement.
- Exact real-world metric calibration for every pixel.
- Photorealistic occlusion reasoning beyond simple depth ordering.

---

## 1) Inputs and assumptions

### 1.1 Empty-room background + layout signals
We assume we can extract a **room layout** from an empty-room image using **UniDepth v2** (or equivalent), producing:
- **Depth map** \(D(x,y)\)
- Optional **surface normals** \(N(x,y)\)
- A coarse **layout segmentation**: floor / wall(s) / ceiling (can be derived from depth+normals + RANSAC plane fitting).

From these we construct:
- A **floor mask** \(F\)
- A **ceiling mask** \(C\)
- One or more **wall masks** \(W_i\)
- Optionally **planes** in camera coordinates: \(\pi_{floor}, \pi_{ceiling}, \pi_{wall_i}\)

### 1.2 Coordinate system (image space)
We define every object instance as a 2D bounding box in image coordinates:
- Image width \(W\), height \(H\)
- Box \(b = (x_1, y_1, x_2, y_2)\) with:
  - \(0 \le x_1 < x_2 \le W\)
  - \(0 \le y_1 < y_2 \le H\)

We also allow optional metadata per box:
- `class_id` (e.g., `hospital_beds`)
- `instance_id`
- `yaw_bin` (coarse orientation bucket in the image, optional)
- `support`: relation to another object or room surface (floor/wall/ceiling)
- `z_order` (paint order / occlusion order for inpainting)

### 1.3 Object priors (approximate physical size)
Each class has nominal real-world dimensions with tolerance:
- \( (h, w, d) \pm 2\sigma \)
- We won’t fully solve metric scaling in v0; instead we use a **pixel-scale prior** derived from depth in the region:
  - approximate pixel-to-meter scale using floor plane + camera intrinsics (if available), or
  - learn a coarse mapping from depth percentiles to expected pixel height of “known” objects.

At minimum, we enforce class-specific **aspect ratio** and **relative size** priors in pixel space.

---

## 2) Scene Spec (what we output)

### 2.1 JSON schema (v0)

Example:

```json
{
  "image_id": "room_001",
  "image_size": {"width": 1024, "height": 768},
  "room_layout": {
    "floor_mask_path": "…",
    "ceiling_mask_path": "…",
    "wall_masks": [{"id": "wall_0", "mask_path": "…"}]
  },
  "instances": [
    {
      "instance_id": 1,
      "class_id": "hospital_beds",
      "box_xyxy": [120, 260, 780, 700],
      "support": {"type": "attach_floor"},
      "z_order": 10
    },
    {
      "instance_id": 2,
      "class_id": "patient_monitors",
      "box_xyxy": [680, 310, 760, 430],
      "support": {"type": "mount_on", "target_instance_id": 1, "mode": "bedside"},
      "z_order": 20
    }
  ],
  "relations": [
    {"type": "non_overlap", "a": 1, "b": 2},
    {"type": "on_top_of", "a": 2, "b": 1, "touching": true}
  ]
}
```

### 2.2 Inpainting contract
Inpainting requires:
- Where to paint: each `box_xyxy`
- In what order: `z_order` (higher paints later)
- Optional: hard constraints on overlap (occlusions)
- Optional: “container” relations for “inside” placement (e.g., monitor inside open cabinet)

---

## 3) Constraint Program formulation

We model each instance \(i\) with variables:
- \(x1_i, y1_i, x2_i, y2_i\) (integers, pixel coords)
- Derived: \(w_i = x2_i-x1_i\), \(h_i = y2_i-y1_i\)
- Optional: `yaw_bin_i`, `z_order_i`
- Discrete support type: `support_i ∈ {floor, wall_k, ceiling, on_object(j), in_object(j)}`

We solve:
> Find assignments to variables such that **all hard constraints** are satisfied and **soft constraints** are optimized (or sampled).

Recommended solver families:
- **OR-Tools CP-SAT** (good for mixed integer + boolean constraints)
- Z3 (SMT) if you prefer expressive constraints
- Sampling + rejection as a baseline, then upgrade to CP-SAT for scale

---

## 4) Feasible regions from UniDepth v2

We use room layout to define regions where box anchors can lie.

### 4.1 Anchor point convention
Each instance has an anchor depending on support:
- **Floor-attached**: anchor is bottom center \((x_c, y_2)\)
- **Ceiling-attached**: anchor is top center \((x_c, y_1)\)
- **Wall-mounted**: anchor is box center projected onto wall mask
- **On-top-of**: anchor is bottom center touching the supporting box top
- **Inside**: box fully contained inside container box

### 4.2 Region constraints
We convert masks into constraints:
- Floor-attached: bottom edge must lie on/near floor region
  - \( (x_c, y_2) \in F \) (or within a tolerance band around floor boundary)
- Ceiling-attached: top anchor must lie on ceiling region
  - \( (x_c, y_1) \in C \)
- Wall-mounted: back edge/center must lie on wall region
  - \( (x_c, y_c) \in W_k \)

Depth consistency (optional, useful):
- For floor-attached objects, pixels just below the box should have similar depth to floor at that x-position.
- For wall-mounted objects, depth at box center should align with wall plane.

---

## 5) Hard constraints (always enforced)

### 5.1 Box validity
- `x1 < x2`, `y1 < y2`
- Stay inside image bounds.

### 5.2 Class-specific aspect ratio + size priors (pixel space)
For each class \(c\):
- Aspect ratio interval: \( r_{min}(c) \le w_i/h_i \le r_{max}(c) \)
- Size interval: \( h_{min}(c) \le h_i \le h_{max}(c) \) (or based on depth bins)

### 5.3 Non-overlap / overlap rules
Define overlap policy per class pair:
- **Hard non-overlap** for large furniture: bed vs bed, bed vs cabinet, cabinet vs cabinet
  - IoU\(b_i,b_j\) ≤ \(\epsilon\) or axis-separation constraints.
- **Allowed overlap** for “on top of” / “held” items: kidney tray on overbed table.
- **Containment** for “inside” relations: monitor inside open locker:
  - \(x1_{child} \ge x1_{parent}\), \(y1_{child} \ge y1_{parent}\),
  - \(x2_{child} \le x2_{parent}\), \(y2_{child} \le y2_{parent}\)

### 5.4 Support / attachment constraints (examples)

**Floor-attached (must touch floor)**:
- hospital beds
- standing cabinets / lockers
- IV poles
- wheelchairs
- stretchers
- waste bins

Constraint form:
- anchor \((x_c, y_2)\) ∈ floor region band
- optionally: `y2` near floor boundary at `x_c` within ±t pixels

**Ceiling-attached**:
- privacy curtains/screens (rail-mounted)

Constraint form:
- top anchor near ceiling boundary band
- optionally: curtain extends down from ceiling to floor region band

**Wall-mounted**:
- monitors (if wall-mounted)
- exam light (if wall-mounted)

Constraint form:
- center ∈ wall mask, and box depth consistent with wall depth

**On-top-of / supported by another item**:
- thermometer on bedside table
- kidney tray on overbed table

Constraint form (touching):
- `a on b`: \(y2_a ≈ y1_b\) (or `y2_a == y1_b` within tolerance)
- horizontal alignment constraint: overlap in x-range

**On/inside container**:
- monitor in an open locker/cabinet

Constraint form:
- containment + optional “paint order”: container painted first, then contained object

### 5.5 Minimum clearance / accessibility (optional but strong)
For beds and large furniture, require walkway clearance:
- Maintain a minimum free band around bed edges (approximate by expanding box by margin and enforcing no other large object intersects).

---

## 6) Soft constraints (optimize or sample with bias)

Soft constraints guide realism but aren’t required:
- **Prefer beds aligned** with room long axis (estimate via wall orientation).
- **Prefer bedside locker next to bed**:
  - distance between bed and locker in x is small
  - locker bottom touches floor
- **Prefer monitors near head of bed** (relative position constraint).
- **Prefer IV pole near bed** but not intersecting.
- **Prefer waste bin near wall**.

Implementation choices:
- CP-SAT objective: maximize sum of soft scores
- Or: sample candidates then accept with probability proportional to score

---

## 7) Sampling strategy (how to generate many layouts)

### 7.1 Two-stage sampling (recommended)
1) **Place anchors** for “structural” items first:
   - beds, cabinets, curtains
2) **Place dependent items**:
   - monitors (on wall or on bed/table), IV pole near bed, kidney tray on table, etc.

### 7.2 Feasible-region sampling
For each item:
- sample anchor points from allowed region mask
- sample size/aspect ratio from priors conditioned on depth bin
- derive box coordinates from anchor and size
- enforce constraints incrementally (with backtracking or CP solve)

### 7.3 Painting / occlusion order (`z_order`)
Default:
- “background-attached” items first: curtains, cabinets, beds
- smaller items later: trays, monitors

If two boxes overlap and overlap is allowed:
- later `z_order` paints on top

---

## 8) Minimal class constraint table (starter)

These are initial defaults; refine over time.

- **hospital beds**: attach_floor; large; non-overlap with other beds/cabinets; prefer aligned with wall axis.
- **bedside lockers/cabinets**: attach_floor; near bed; can contain small items if “open”.
- **overbed tables**: attach_floor; must overlap bed footprint in x; height limited (visual).
- **IV stands/poles**: attach_floor; near bed; slender aspect.
- **privacy screens/curtains**: attach_ceiling; spans near bed region; may overlap bed in x.
- **patient monitors**:
  - mount_on bed/table OR mount_wall; small; if mount_on: touching constraint.
- **thermometer / glucometer / pulse oximeter**: on_top_of table/locker OR held by “patient” (future).
- **kidney trays**: on_top_of table OR bed; small flat aspect.
- **waste bins**: attach_floor; near wall; small.

---

## 9) Outputs for training/inpainting

For each generated layout:
- `layout.json` (scene spec)
- `layout_preview.png` (optional debug overlay)
- per-instance box list for inpainting prompts
- per-instance relation list (support/containment/paint order)

---

## 10) Next steps (v1+)

- Add explicit 3D cuboid variables and project to image using camera intrinsics.
- Use UniDepth planes to enforce more consistent metric scaling.
- Add occlusion reasoning with depth ordering (paint order consistent with depth).
- Learn priors from real ward photos (distributions over distances/placements).
- Add a constraint library per class that can be extended without touching solver core.


