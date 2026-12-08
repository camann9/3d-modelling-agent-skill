# 3D Modelling Agent Skill

An autonomous, harness-agnostic **Agent Skill** for procedural 3D architectural, woodworking, interior, and mechanical modelling.

Built around pure-Python headless rendering (Open3D CPU raycasting + `resvg_py` SVG rasterization — **zero Chrome or GUI dependencies**), single-pass glTF metadata/connectivity/collision validation, procedural seamless wood-grain textures, photo-to-3D PnP camera calibration, a 1D lumber cut-list optimizer, and an on-demand interactive Three.js WebGL viewer with First-Person Walk Mode and 2D region review comments.

Works with **Claude Code**, **Codex**, **Cursor**, **Antigravity**, **Gemini CLI**, or any agent harness supporting the [Agent Skills](https://agentskills.io) `SKILL.md` format.

---

## Features

- **Procedural 3D Modelling Toolkit (`interior_helpers.py`, `scene_builder.py`)**
  - US-inch coordinate system (`1.0 = 1"`) with standard US lumber profiles (`1x2` through `6x6`).
  - Coordinate-safe primitives: axis-explicit cylinders (`make_cylinder_axis`, `make_y_cylinder`), hollow tubes/glands (`make_annulus_axis`), routed polyline cables (`make_polyline_cable`), lathed profiles (`make_lathe`), parallel-transported tubes (`make_tube_along_path`), and beveled cushions (`make_beveled_cushion`).
  - Woodworking joinery helpers: arbitrary 3D grain-aligned UVs (`lumber_aligned_uv`, `make_wood_box`), 2D half-plane miter clipping (`clip_poly_halfplane`, `extrude_convex_poly_xy`), and mitered room-perimeter trim & coved ceiling sweeps (`sweep_profile_around_polygon`, `build_coved_ceiling`).
- **Seamless Procedural Wood Textures (`procedural_textures.py`)**
  - Pure NumPy + Pillow 1024×1024 seamless JPEG wood-grain generator (zero external assets) with 9 built-in species presets (`american_walnut`, `quartersawn_white_oak`, `natural_cherry`, `smoked_oak`, `clear_redwood`, `western_red_cedar`, `white_stained_pine`, `light_brown_pine`, `sage_stained_pine`).
- **Pure-Python Headless Ray-Tracing Renderer (`renderer.py`)**
  - Open3D Embree CPU raycasting for `.glb`/`.gltf`/`.obj`/`.stl`/`.ply` or in-memory `trimesh.Scene` objects.
  - Bilinear UV texture sampling with `baseColorFactor` tinting, soft multi-sample sun shadows, strided smoothed contact ambient occlusion (`ao_stride`), crease & joinery-seam edge lines, multi-layer alpha ray-peeling for X-ray cutaways, reusable Embree BVHs, parallel multi-angle rendering, and 3D-to-2D callout/HUD annotations.
  - Pure-Python SVG-to-PNG rasterization (`resvg_py`) and orthographic exterior wall envelope scanning (`scan_exterior_wall_envelope`).
- **Single-Pass Validation & Lumber Cut-List Optimizer (`review_tools.py`)**
  - `validate`: Single-load glTF `extras` metadata validation, structural connectivity checks, and FCL mesh-to-mesh collision/penetration detection.
  - `bom`: Extracts lumber dimensions from `model.glb` and optimizes 1D stock cutting across available yard lengths (e.g. `8 ft`, `12 ft`) with configurable saw kerf.
  - `comments` / `verify-comment`: Fetches open WebGL viewer review comments and renders exact camera-matched verification snapshots.
- **Interactive WebGL Viewer (`resources/server/main.py` & `resources/client/`)**
  - FastAPI + Three.js viewer with SSE live reloading on `model.glb` save, auto-framing Orbit presets, **First-Person Walk Mode** (`V` toggle, WASD + mouse look + wall/furniture collision sliding + eye height & zoom), cycleable lighting modes (`L`: Daylight / Evening Lamps / Bright Flat), per-layer and per-component Opaque/X-Ray/Hidden toggles, `Shift+Click` multi-select, and **`Ctrl+Drag` 2D rectangle region comments** (capturing cropped + context JPEGs, camera pose, and 256-ray 3D component bounds).
- **Photo-to-3D Calibration & Visual Diffing (`camera_calibrator.py`, `visual_diff_engine.py`, `photo_normalizer.py`)**
  - PnP camera pose solver with optional radial distortion (`k1`), ray-to-plane 3D photo measurement (`backproject_to_plane`), and occlusion-aware visible-edge overlays onto site photos.

---

## Installation

### 1. Install the Skill into Your Agent Harness

Clone this repository into your harness's skills directory:

```bash
# Generic / Antigravity / Codex (workspace-local)
git clone https://github.com/camann9/3d-modelling-agent-skill.git .agents/skills/3d_modelling

# Claude Code (user-global)
git clone https://github.com/camann9/3d-modelling-agent-skill.git ~/.claude/skills/3d_modelling

# Cursor (user-global)
git clone https://github.com/camann9/3d-modelling-agent-skill.git ~/.cursor/skills/3d_modelling
```

### 2. Install Python Dependencies (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r resources/requirements.txt
```

---

## Quick Start

```bash
# 1. Generate a sample glTF scene
python3 resources/headless_rendering_tool/scene_builder.py ./demo_project

# 2. Validate metadata, connectivity, and collisions
python3 resources/headless_rendering_tool/review_tools.py validate ./demo_project/model.glb

# 3. Render a headless preview image (no browser/GUI required)
python3 resources/headless_rendering_tool/renderer.py ./demo_project/model.glb ./demo_project/preview.png 1024

# 4. Launch the interactive WebGL viewer (Orbit + Walk Mode + Region Comments)
python3 resources/server/main.py --model ./demo_project/model.glb --port 8000
# Open http://localhost:8000

# 5. Generate seamless procedural wood textures
python3 resources/headless_rendering_tool/procedural_textures.py ./textures --species american_walnut,quartersawn_white_oak
```

---

## Repository Structure

```text
.
├── SKILL.md                                     # Agent skill instructions & workflow guide
├── README.md                                    # Public documentation
├── LICENSE                                      # MIT License
└── resources/
    ├── requirements.txt                         # Python dependencies
    ├── client/                                  # Three.js interactive WebGL viewer (HTML/CSS/JS)
    ├── server/
    │   └── main.py                              # FastAPI live-reload & review-comments server
    └── headless_rendering_tool/
        ├── review_tools.py                      # Unified CLI: validate, comments, verify-comment, bom
        ├── renderer.py                          # Pure-Python Open3D raycaster & resvg_py SVG rasterizer
        ├── interior_helpers.py                  # Primitives, grain UVs, miters, trim sweeps, parallel render
        ├── procedural_textures.py               # Seamless 1024x1024 procedural wood-grain generator
        ├── scene_builder.py                     # Procedural scene builder & US lumber profiles
        ├── metadata_checker.py                  # glTF extras metadata & physical contact validator
        ├── clipping_checker.py                  # FCL mesh collision/penetration checker
        ├── camera_calibrator.py                 # PnP camera calibration & ray-to-plane photo measurer
        ├── visual_diff_engine.py                # Occlusion-aware visible-edge photo overlay & diff metrics
        └── photo_normalizer.py                  # Bilateral filter & Canny edge extractor
```

---

## License

MIT License — see [LICENSE](LICENSE).
