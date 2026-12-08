---
name: 3d_modelling
description: Autonomous 3D architectural, woodworking, interior, and mechanical modelling studio. Builds procedural 3D scenes in US inches with glTF metadata, validates connectivity and collisions, generates seamless procedural wood textures, renders photorealistic headless Open3D views and SVG blueprints, calibrates cameras against reference photos, serves an interactive WebGL viewer with Walk Mode and region comments, and optimizes lumber cut lists.
---

# 3D Modelling Skill

Procedural 3D modelling system paired with a pure-Python headless Open3D ray-tracing renderer, fast single-pass metadata/connectivity/collision validation, procedural wood-grain textures, photo-to-3D camera calibration, an on-demand interactive WebGL viewer (Orbit + First-Person Walk Mode + 2D region comments), and a 1D lumber cut-list optimizer.

---

## 1. Environment & Project Layout

### Python Dependencies
All skill scripts run headless in Python 3.10+ (zero Chrome / display server required). Install into your active Python environment or virtual environment from `resources/requirements.txt`:

```bash
pip install -r <skill-dir>/resources/requirements.txt
```

### Recommended Project Structure
Individual modelling projects live under `projects/<project-name>/` (or any working directory):

```text
projects/<project-name>/
├── README.md           # Project scope, measurements, and overview
├── AGENTS.md           # Optional project-specific instructions (or CLAUDE.md, etc.)
├── model.glb           # Single source of truth (glTF 2.0 binary with embedded extras metadata)
├── preview.png         # Current offscreen hero render
├── viewer_config.json  # Optional WebGL viewer spawn pose, walk mode, and lighting rig
└── renders/            # Compact multi-angle JPEG renders (< 450 KB each)
```

> [!NOTE]
> Track design revisions via Git commits rather than duplicating binary revision folders. Runtime viewer state (`camera.json`, open comments, comment snapshots) is stored outside the repo under `<tempdir>/3d_modelling_viewer/<project>` (or `MODEL3D_STATE_DIR`).

### Existing-Conditions vs. Proposed-Design Separation
When modelling modifications or furniture inside an existing structure:
- Keep the **authoritative existing-conditions model** strictly read-only in its own base project (`projects/<base_model>/model.glb`, with all existing elements tagged `scope: "out-of-scope"`).
- Place **proposed designs** (fences, built-ins, structural retrofits, equipment layouts) in separate downstream projects (`projects/<proposal>/`) that load the cached base `.glb` directly via `trimesh.load(..., force="scene")` (`~0.03s`), apply localized in-memory trims or wall-tint overrides, and add `in-scope` components + connectors without mutating the base model.

---

## 2. Modelling, Geometry & Metadata Invariants

### Core Geometry Rules
1. **Units (US Inches):** All 3D coordinates and dimensions use inches (`1.0 = 1"`), right-handed Y-up.
2. **US Lumber Profiles:** Prefer standard nominal profiles (`1x4`, `1x6`, `2x2`, `2x4`, `2x6`, `4x4`, `6x6`) using actual finished dimensions (`2x4` = `1.5" × 3.5"`, `4x4` = `3.5" × 3.5"`, `2x6` = `1.5" × 5.5"`, `2x2` = `1.5" × 1.5"`). Format lengths with inches syntax (e.g., `48"`).
3. **Component Scoping:**
   - **`in-scope`**: Actively designed components (framing, posts, rails, cabinetry, enclosures, hardware, connectors). Strictly validated for metadata, connectivity, and collisions.
   - **`out-of-scope`**: Existing reference geometry (existing house, terrain, site slabs, foliage, reference props). Exempt from metadata/connectivity checks and ignored for pairwise out-of-scope overlaps.
4. **Connectivity & Physical Contact:** Every `in-scope` non-connector must appear in at least one connector's `connects` list, and every connected target must physically touch its connector within `0.25"` without penetrating other components by `> 0.05"`. Use hairline `0.02"–0.04"` assembly seams so close-ups look airtight while passing both contact and clipping checks.
5. **Grain-Aligned Lumber & Tight Mitered Joinery:**
   - Align wood texture UV `V` strictly along each board's true 3D longitudinal axis (vertical for posts/stiles/pickets, horizontal along X/Z for rails/beams/shelves, and along the exact slope vector for angled rafters/struts) using `interior_helpers.lumber_aligned_uv()` or `make_wood_box()`.
   - When shaping angled timbers with half-plane clips (`clip_poly_halfplane` + `extrude_convex_poly_xy`), **extend unclipped bar stock well past both intersections before clipping** so mitered ends seat solid with zero triangular corner gaps.
   - Match sloped member plumb-cut depth mathematically to mating ridge/header stock (`H_perp = W_ridge * cos(alpha)`) so top and bottom edges align flush.
6. **Trimesh & CAD Gotchas:**
   - **`cylinder` +Z trap:** `trimesh.creation.cylinder` aligns along `+Z`, not `+Y`. Always use `interior_helpers.make_y_cylinder()` or `make_cylinder_axis(..., axis="x"|"y"|"z")`.
   - **Triangle filtering without `networkx`:** `trimesh.Trimesh.split()` requires `networkx`; use `geom.submesh([bool_face_mask], append=True)` to trim or filter triangles cleanly.
   - **Single-mesh multi-tone assemblies:** For multi-color solid furniture, appliances, lamps, or props, merge sub-parts with `colorize_mesh()` (per-vertex RGBA) + `merge_parts()` into ONE selectable mesh anchored by ONE real physical connector (`felt_pad`, `wall_bracket`, `ceiling_mount`, `french_cleat`, `p_clamp`) to prevent internal self-clipping.

### Component Metadata Specification (`glTF extras`)
Every `in-scope` mesh must store its metadata inside glTF `extras`:

| Applies To | Mandatory `extras` Fields | Notes / Examples |
|---|---|---|
| **All `in-scope`** | `scope`, `name`, `type`, `description`, `material` | `scope`: `"in-scope"`; optional `layer` (groups meshes in viewer X-Ray/Hide toggles) |
| **Lumber** (`fence_post`, `fence_rail`, `fence_picket`, or any lumber part for BOM) | `lumber_size`, `length` | e.g. `"4x4"`, `"48\""` |
| **Connectors** (`connector`) | `connector_type`, `hardware_spec`, `connects`, `fasteners` | `connects`: non-empty list of exact mesh names; e.g. `["post_1", "rail_1"]` |
| **Gates** (`gate`) | `hardware_spec` | Hinge, latch, and anti-sag hardware schedule |
| **Reference** (`out-of-scope`) | `scope` | Set `scope: "out-of-scope"` (plus `name`, optional `layer: "reference"`) |

**Examples (`in-scope` connector & `out-of-scope` reference):**
```json
{
  "scope": "in-scope",
  "name": "toescrew_rail_bay1_a",
  "type": "connector",
  "layer": "hardware",
  "connector_type": "fence_bracket",
  "hardware_spec": "GRK R4 #10 x 3-1/8\" 316SS",
  "connects": ["post_front_1", "rail_bay1_upper"],
  "fasteners": "2x #10 x 3-1/8\" 316SS Structural Toe-Screws",
  "material": "316 Stainless Steel",
  "description": "Concealed stainless toe-screws fastening upper rail to post"
}
```
```json
{
  "scope": "out-of-scope",
  "name": "existing_walls",
  "type": "exterior_walls",
  "layer": "reference",
  "description": "Existing Structure (Reference Geometry)"
}
```

---

## 3. Tooling & Interactive WebGL Viewer

All skill tooling lives inside this skill's `resources/` directory (referred to below as `<skill-dir>/resources/`; run with your project's Python interpreter, e.g., `python3` or `.venv/bin/python3`):

* **`headless_rendering_tool/review_tools.py`**: Primary validation, comments, & BOM CLI:
  - `validate <model.glb> [--contact 0.25] [--clip 0.05] [--bounds p1,p2]` — single-load metadata, connectivity, and FCL clipping check (`~2s`) plus optional component `XYZ` bounds.
  - `comments list` / `comments clear [id ...]` — inspect or clear open 3D viewer comments.
  - `verify-comment <model.glb> <comment_id> <out.jpg>` — fast `~2.5s` snapshot from a comment's exact saved camera pose.
  - `bom <model.glb> [--stocks 8,12] [--kerf 0.25]` — on-demand lumber BOM & 1D yard-stock cut-list optimizer.
* **`headless_rendering_tool/renderer.py`**: Pure-Python Open3D CPU raycaster + `resvg_py` SVG rasterizer (zero Chrome). Supports `.glb`/`.gltf`/`.obj`/`.stl`, bilinear textures with `baseColorFactor` tinting, double-sided lighting, optional ray-traced soft sun shadows & strided smoothed contact AO (`ao_stride`), direct JPEG saving when output ends in `.jpg`/`.jpeg` (`jpeg_quality`), member-seam + crease edge lines, multi-layer alpha ray-peeling (`max_transparent_layers`), BVH reuse (`prepare_raycast_scene`), in-memory scenes (`extract_scene_geometries`), 3D-to-2D HUD annotations (`lines`, `labels`, `title_card`, `legend`), and `scan_exterior_wall_envelope()`.
* **`headless_rendering_tool/interior_helpers.py`**: Consolidated architectural, furniture, woodworking, & mechanical geometry + rendering toolkit:
  - **Materials & UVs:** `load_jpeg_pil`, `encode_jpeg_pil`, `make_solid_mat`, `make_tex_mat`, `build_material_palette`, `deterministic_board_seed`, `lumber_aligned_uv`, `apply_box_uv_and_mat`, `colorize_mesh`, `merge_parts`.
  - **Primitives:** `make_box`, `make_wood_box`, `make_y_cylinder`, `make_cylinder_axis`, `make_annulus_axis`, `make_oriented_box`, `make_lathe`, `make_tube_along_path`, `make_cyl_between`, `make_polyline_cable`, `make_beveled_cushion`.
  - **Woodworking, Moldings & CAD:** `clip_poly_halfplane`, `oriented_beam_poly`, `extrude_convex_poly_xy`, `orient_faces_along`, `slice_mesh_horizontal`, `sweep_profile_around_polygon`, `build_coved_ceiling`, `build_craftsman_picture_rail`, `build_craftsman_baseboard`.
  - **Photo Textures & Comparisons:** `make_seamless_tile`, `rectify_wall_art_from_photo`, `generate_mirror_reflection_texture`, `make_side_by_side_comparison`, `make_comparison_mosaic`, `make_option_card`, `make_option_grid`.
  - **Fast Rendering & Room Inspector:** `cull_geometries_for_interior`, `render_views_parallel`, `INTERIOR_RENDER_PRESET`, and generic CLI (`list-rooms <zones.json>` / `inspect-room <zones.json> <model.glb> "<Room>"`).
* **`headless_rendering_tool/procedural_textures.py`**: Zero-asset seamless 1024×1024 procedural wood-grain JPEG generator (`generate_wood_texture_pil`, `ensure_wood_textures`) with built-in species presets (`american_walnut`, `quartersawn_white_oak`, `natural_cherry`, `smoked_oak`, `clear_redwood`, `western_red_cedar`, `white_stained_pine`, `light_brown_pine`, `sage_stained_pine`).
* **`headless_rendering_tool/{camera_calibrator,visual_diff_engine,photo_normalizer}.py`**: Photo-to-3D PnP camera calibration with optional `k1` radial distortion & `backproject_to_plane()` measurement, occlusion-aware visible-edge photo overlays (`--prefixes`), and bilateral-filter edge extraction.
* **`headless_rendering_tool/{scene_builder,metadata_checker,clipping_checker}.py`**: Procedural scene builder class (`LUMBER_ACTUAL` profiles) and standalone validators (reused by `review_tools.py`).
* **`client/` & `server/main.py`**: Interactive Three.js WebGL viewer + FastAPI backend with SSE live reloading, auto-framing orbit presets, First-Person Walk Mode (`V` toggle, WASD + mouse look + collision sliding + eye-height/zoom controls), cycleable Lighting Modes (`L`: Daylight / Evening Lamps / Bright Flat), per-layer & per-component Opaque/X-Ray/Hidden toggles, `Shift+Click` multi-select, **`Ctrl+Drag` 2D rectangle region comments** (capturing cropped + context JPEGs, camera pose, and 256-ray 3D hit detection), and an **Open Comments** zippy.

### Starting the Live Viewer (On-Demand Only)
Start only when requested or iterating interactively, and shut it down when finished:

```bash
python3 <skill-dir>/resources/server/main.py --model projects/<project-name>/model.glb --port 8000
```

You can also pass `--project <name>` (resolves `./projects/<name>` from the current working directory), `--project-dir /path/to/dir`, or set `MODEL3D_PROJECT` / `MODEL3D_PROJECT_DIR` / `MODEL3D_MODEL_PATH` when launching via `uvicorn`. Share `http://localhost:8000` (or `http://<host-ip>:8000` on a LAN/remote host).

#### Optional Per-Project `viewer_config.json`
Place a `viewer_config.json` in the project directory to customize initial camera mode, walk spawn, and interior/evening lighting:
```json
{
  "default_mode": "walk",
  "walk_spawn": { "floor_y": 0.0, "x": 0.0, "z": 120.0, "eye_height": 64.0, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov": 62.0 },
  "orbit_spawn": { "position": [180.0, 120.0, 180.0], "target": [0.0, 48.0, 0.0], "fov": 50.0 },
  "lighting": {
    "label": "☀️ Daylight",
    "exposure": 1.12,
    "ambient_intensity": 0.56,
    "spot_lights": [{ "pos": [0, 110, 80], "target": [0, 40, -60], "color": "#fff8ea", "intensity": 2.6, "cast_shadow": true }],
    "point_lights": [{ "pos": [0, 84, 0], "color": "#fff8ee", "intensity": 1.6 }],
    "lamps_mode": {
      "label": "🪔 Evening Lamps",
      "background": "#1a2232",
      "lamp_shade_meshes": { "floor_lamp_shade": { "color": "#ffd384", "intensity": 0.7 } },
      "lamp_no_shadow_meshes": ["floor_lamp_shade"],
      "sources": [{ "type": "point", "pos": [48, 62, -20], "color": "#ffd07c", "intensity": 3.2, "cast_shadow": true }]
    }
  }
}
```

---

## 4. Design & Review Workflow

### A. Fast Interactive Loop (Live Viewer Running — `~5–10s` per cycle)
When iterating interactively in the live viewer, skip full multi-angle offline renders and BOM calculations unless requested:

1. **Fetch Open Comments & Inspect Snapshots:**
   ```bash
   python3 <skill-dir>/resources/headless_rendering_tool/review_tools.py comments list
   ```
   For every `region` comment, inspect both `crop_image_path` and `context_image_path` before editing. Apply symmetric fixes across mirrored assemblies (front/back, left/right).
2. **Edit, Rebuild `model.glb`, & Validate (`~4.5s`):**
   ```bash
   python3 projects/<project>/build_model.py && \
   python3 <skill-dir>/resources/headless_rendering_tool/review_tools.py \
     validate projects/<project>/model.glb --bounds <optional_prefixes>
   ```
   Saving `model.glb` automatically live-reloads connected browsers via SSE.
3. **Optional Exact-Angle Visual Verification (`~2.5s`):**
   ```bash
   python3 <skill-dir>/resources/headless_rendering_tool/review_tools.py \
     verify-comment projects/<project>/model.glb <comment_id> /tmp/verify.jpg
   ```
4. **Clear Processed Comments** (syncs browser UI via SSE):
   ```bash
   python3 <skill-dir>/resources/headless_rendering_tool/review_tools.py \
     comments clear <id1> <id2>
   ```

### B. Self-Correction, Final Sign-Off & Fabrication Outputs
- **Self-Correction (up to 5 passes):** If `validate` reports metadata/connectivity/clipping issues or visual inspection reveals gaps/misalignment, adjust parameters, rebuild, and re-verify until clean.
- **Final Sign-Off Renders:** Render full quality (`ssaa=2`) multi-angle compact JPEGs (`< 450 KB`) + `preview.png`, and visually inspect every generated image before presenting or committing.
- **On-Demand BOM & Miter Layout Cheat Sheet:** Run `review_tools.py bom projects/<project>/model.glb --stocks 8,12` when requested. For woodworking builds with angled cuts (rafters, struts, gables), include a **Miter Layout Cheat Sheet** listing each board's square-cut blank length and exact tape-measure mark distances (to `1/16"`) along top and bottom edges.

---

## 5. Specialized Modelling Patterns

### A. Interior Rooms & Reference-Photo Reconstruction
1. **Room Envelope & Openings:** If a project includes `floor_plan_zones.json` and a base `.glb`, run `interior_helpers.py list-rooms` / `inspect-room` to extract exact floor/ceiling elevations, polygons, and door swings before placing trim or furniture.
2. **Moldings & Coves:** Use `sweep_profile_around_polygon()`, `build_coved_ceiling(..., n_arc=24)` (24 arc segments prevent horizontal facet banding on curved coves), `build_craftsman_picture_rail()`, and `build_craftsman_baseboard()`.
3. **Interior Lighting & Surfaces:**
   - Use `INTERIOR_RENDER_PRESET` (`cast_shadows=False` so roofs do not black out interiors, `sky_intensity=0.84`, `sun_intensity=0.32`, oblique `sun_dir=[0.36, 0.56, 0.74]`, `ao_radius=26.0`, `ao_strength=0.44`, `ao_stride=3`, `seam_lines=False`).
   - Compensate downward-facing ceilings (`n_y = -1` receives warm ground bounce in `renderer.py`) with pure-white albedo `(255, 255, 255)`.
   - Use `generate_mirror_reflection_texture()` for convincing mirrors, `make_seamless_tile()` for photo fabric/wood swatches, and `rectify_wall_art_from_photo()` for perspective-rectified wall artwork.
4. **Low-Payload Bulk Photo Audits & Multi-Option Cards:** When working from >4 reference photos, downscale thumbnails into a scratch directory and stitch side-by-side audits into `<200 KB` contact sheets via `make_comparison_mosaic()`. For multi-finish or layout comparisons, generate labeled 2-angle cards (`make_option_card`) and master grids (`make_option_grid`) with inset material swatches.

### B. Mechanical, Enclosure & Structural Cutaway Assemblies
1. **Parameterized Opaque + X-Ray Builds:** Expose a `build_scene(xray: bool = False)` flag that switches outer housings/enclosures/insulation to translucent PBR materials (`alphaMode="BLEND"`, alpha `0.22–0.28`), and render X-ray cutaways with `max_transparent_layers=8` so internal wiring, fasteners, and brackets remain crisp.
2. **Custom Viewer Layers:** Assign semantic `layer` tags in `extras` (e.g., `"enclosure"`, `"wiring"`, `"hardware"`, `"reference"`) so users can toggle individual subsystems between Opaque, X-Ray (click-through), and Hidden in the WebGL viewer.
3. **Routed Cables, Fasteners & Callout Diagrams:** Use `make_polyline_cable()`, `make_annulus_axis()`, and `make_cylinder_axis()` for harnesses, glands, standoffs, and bolts. Use `renderer.py`'s `annotations` dict (`labels` with leader lines, `lines` with dimension badges, `title_card`, `legend`) to produce self-explanatory assembly diagrams.

### C. Photo-to-3D Calibration & Blueprint Extraction
1. **PnP Camera Calibration & Ray-to-Plane Measurement:** Supply 6+ 3D-to-2D landmark correspondences to `camera_calibrator.py` (`optimize_distortion=True` for phone/wide-angle photos), verify `< 3 px` RMSE via `draw_reprojection_validation()`, then call `backproject_to_plane(cam, u, v, axis, plane_val)` to measure real-world feature bounds directly off site photos.
2. **Occlusion-Aware Visual Diffs:** Run `visual_diff_engine.py <model.glb> <photo> <camera.json> <out_dir> [--prefixes ...]` to project visible-only model edges onto reference photos and quantify alignment residuals in pixels.
3. **Imported CAD & Blueprint Rules:**
   - Always load world-transformed meshes via `extract_world_geometries()` (`scene.dump(concatenate=False)`) and keep `double_sided=True` so mixed-winding CAD exports never turn black.
   - Use `scan_exterior_wall_envelope()` instead of thin plane slices (`abs(x - x_wall) < 2`) so canted bays, bumpouts, and dormers are never missed.
   - Use `slice_mesh_horizontal()` + `render_svg_to_png()` (`resvg_py`) for vector floor plans and elevations.
   - **Lock Compass Labels to Landmarks:** Before labeling North/South/East/West or Left/Right on any blueprint, verify at least two asymmetric physical landmarks against photos/aerials so mirrored axes cannot invert orientation.

---

## 6. Performance Best Practices

1. **Share a Small JPEG-Backed `PBRMaterial` Palette (`< 1.5s` GLB Exports):** Never give dozens of individual boards separate `PBRMaterial` instances pointing to an uncompressed `PIL.Image` (`trimesh` re-encodes PNG once per unique material). Pre-encode textures once as JPEG (`encode_jpeg_pil()` / `load_jpeg_pil()` / `procedural_textures.generate_wood_texture_pil()`) and share 5–6 `PBRMaterial` tone variants (`build_material_palette()`) across boards.
2. **Load Cached Reference Models:** Load existing-conditions `.glb` scenes directly (`~0.03s`) instead of re-synthesizing reference walls and site geometry on every iteration.
3. **Reuse Embree BVH, Cull Out-of-View Geometry, & Render in Parallel:** Call `prepare_raycast_scene(geoms)` once and pass `prebuilt_scene=ps` across views, or use `render_views_parallel()` (`ThreadPoolExecutor`, leveraging Embree C++ GIL release) for `~4–5×` faster multi-angle renders. Cull distant exterior triangles with `cull_geometries_for_interior()` before building interior BVHs, pass in-memory scenes via `extract_scene_geometries(scene)`, and save directly to `.jpg`.
4. **Draft vs. Final Render Presets & Strided AO:** `renderer.py` automatically traces AO on a strided smoothed sub-grid (`ao_stride`, default `max(2, ssaa)` on large buffers; `ao_stride=3` in `INTERIOR_RENDER_PRESET`) for `2.4×+` speedup with identical soft contact shadows. Use draft mode (`960×720`, `ssaa=1`, `ao_samples=5` → `~1–2s/view`) during iteration and final mode (`1080×810`–`1200×840`, `ssaa=2`, `ao_samples=8–10`, `ao_stride=3`) for sign-off. Keep `edge_max_faces=1200–1800` to skip edge tracing on high-poly foliage.
