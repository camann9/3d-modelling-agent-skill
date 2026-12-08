#!/usr/bin/env python3
"""
Reusable 3D Architectural, Furniture, Woodworking & Mechanical Modelling Toolkit
for the `3d_modelling` skill.

Provides battle-tested primitives, material/UV utilities, parallel rendering helpers,
and visual comparison builders:
  1. Fast JPEG-backed PBR materials, shared tone palettes (`build_material_palette`),
     and per-vertex color merging (`colorize_mesh`, `merge_parts`) for single-mesh
     multi-tone assemblies with zero internal self-clipping.
  2. Coordinate-safe 3D primitives: `make_box`, `make_wood_box`, `make_y_cylinder`,
     `make_cylinder_axis`, `make_annulus_axis`, `make_oriented_box`, `make_lathe`,
     `make_tube_along_path`, `make_cyl_between`, `make_polyline_cable`, and
     `make_beveled_cushion`.
  3. Woodworking & CAD geometry helpers: `lumber_aligned_uv` (3D arbitrary grain axis),
     2D half-plane miter clipping (`clip_poly_halfplane`, `oriented_beam_poly`,
     `extrude_convex_poly_xy`), winding normalization (`orient_faces_along`), and
     horizontal section slicing (`slice_mesh_horizontal`).
  4. Exact mitered room-perimeter trim sweeps (`sweep_profile_around_polygon`) for
     baseboards, picture rails, and curved plaster ceiling coves.
  5. Reference-photo texture utilities (perspective-rectified wall art, seamless
     photo tiles, reflective mirror texture).
  6. Fast parallel rendering (`cull_geometries_for_interior`, `render_views_parallel`,
     `INTERIOR_RENDER_PRESET`) and compact visual comparison sheets
     (`make_side_by_side_comparison`, `make_comparison_mosaic`, `make_option_card`,
     `make_option_grid`).
  7. Generic room-envelope CAD inspector (`inspect_room_envelope` + CLI) for projects
     with a `floor_plan_zones.json` and reference `.glb`.
"""

import argparse
import hashlib
import io
import json
import math
import os
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageEnhance, ImageFont


# Calibrated Open3D headless lighting preset for enclosed interior rooms
# (uses bright daylight sky hemisphere + smooth strided AO; disables roof-blocked sun shadows)
INTERIOR_RENDER_PRESET = {
    "double_sided": True,
    "edge_lines": True,
    "seam_lines": False,
    "crease_darken": 0.88,
    "cast_shadows": False,
    "sun_dir": [0.36, 0.56, 0.74],
    "ao_radius": 26.0,
    "ao_strength": 0.44,
    "ao_stride": 3,
    "sun_intensity": 0.32,
    "sky_intensity": 0.84,
    "spec_strength": 0.12,
    "bg_top": (224, 238, 250),
    "bg_bottom": (246, 250, 255),
}

_FONT_CANDIDATES_REGULAR = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
_FONT_CANDIDATES_BOLD = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


def _load_font(size: int, bold: bool = True):
    """Load a clean sans-serif TrueType font across macOS/Linux/Windows with fallback."""
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        if os.path.exists(path):
            try:
                if path.endswith(".ttc"):
                    return ImageFont.truetype(path, size=size, index=1 if bold else 0)
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Fast Culling & Multi-View Parallel Rendering
# ---------------------------------------------------------------------------

def cull_geometries_for_interior(geometries: list, bbox_min, bbox_max) -> list:
    """Drop distant exterior geometries whose AABB does not intersect the room + sightline box."""
    bmin = np.asarray(bbox_min, dtype=np.float64)
    bmax = np.asarray(bbox_max, dtype=np.float64)
    kept = []
    for g in geometries:
        gb = g.bounds
        if np.all(gb[1] >= bmin) and np.all(gb[0] <= bmax):
            kept.append(g)
    return kept


def render_views_parallel(
    renderer_mod,
    geometries: list,
    view_specs: list,
    ssaa: int = 2,
    ao_samples: int = 8,
    edge_max_faces: int = 1400,
    max_workers: int = 4,
    preset: dict = None,
) -> dict:
    """
    Prepare Embree BVH once and render multiple camera views in parallel via ThreadPoolExecutor
    (~4-5x faster wall-clock iteration). Each view_spec dict needs:
      out_path, res (W, H), pos, target, fov, optional 'up' and 'annotations'.
    """
    from concurrent.futures import ThreadPoolExecutor

    ps = renderer_mod.prepare_raycast_scene(geometries, edge_max_faces=edge_max_faces)
    cfg = dict(INTERIOR_RENDER_PRESET if preset is None else preset)
    if ssaa <= 1 and cfg.get("ao_stride", 1) > 2:
        cfg["ao_stride"] = 2

    def _run_one(v):
        renderer_mod.render_geometries_to_image(
            geometries,
            v["out_path"],
            resolution=v["res"],
            camera_pos=v["pos"],
            camera_target=v["target"],
            camera_up=v.get("up"),
            fov_deg=v["fov"],
            ssaa=ssaa,
            ao_samples=ao_samples,
            annotations=v.get("annotations"),
            prebuilt_scene=ps,
            **cfg,
        )
        return v["out_path"]

    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(view_specs)))) as ex:
        paths = list(ex.map(_run_one, view_specs))
    return {"paths": paths, "prebuilt_scene": ps}


# ---------------------------------------------------------------------------
# Fast JPEG-Backed PBR Materials, Grain UVs & Vertex-Color Multi-Tone Helpers
# ---------------------------------------------------------------------------

def load_jpeg_pil(path: str) -> Image.Image:
    """Load JPEG texture preserving `image.format == 'JPEG'` so trimesh GLB export stays <2s."""
    with open(path, "rb") as f:
        data = f.read()
    img = Image.open(io.BytesIO(data))
    img.load()
    img.format = "JPEG"
    return img


def encode_jpeg_pil(img: Image.Image, quality: int = 92) -> Image.Image:
    """Pre-encode an in-memory PIL.Image as JPEG (`format == 'JPEG'`) for fast compact GLB export."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    out.format = "JPEG"
    return out


def make_solid_mat(
    name: str,
    rgba_255,
    roughness: float = 0.80,
    metallic: float = 0.0,
    double_sided: bool = True,
) -> trimesh.visual.material.PBRMaterial:
    r, g, b = [c / 255.0 for c in rgba_255[:3]]
    a = rgba_255[3] / 255.0 if len(rgba_255) > 3 else 1.0
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=[r, g, b, a],
        roughnessFactor=roughness,
        metallicFactor=metallic,
        alphaMode="BLEND" if a < 0.99 else "OPAQUE",
        doubleSided=double_sided,
    )


def make_tex_mat(
    name: str,
    img_path_or_pil,
    tint=(1.0, 1.0, 1.0, 1.0),
    roughness: float = 0.78,
    metallic: float = 0.0,
    double_sided: bool = True,
) -> trimesh.visual.material.PBRMaterial:
    img = load_jpeg_pil(img_path_or_pil) if isinstance(img_path_or_pil, str) else img_path_or_pil
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorTexture=img,
        baseColorFactor=list(tint),
        roughnessFactor=roughness,
        metallicFactor=metallic,
        doubleSided=double_sided,
    )


def build_material_palette(
    base_image: Image.Image,
    variants: list = None,
    roughness: float = 0.72,
    metallic: float = 0.0,
    double_sided: bool = True,
) -> list:
    """
    Build a small shared palette of JPEG-backed PBRMaterials with subtle baseColorFactor
    tone variations so dozens of boards share 5-6 materials (cutting GLB export time >20x).
    """
    if getattr(base_image, "format", None) != "JPEG":
        base_image = encode_jpeg_pil(base_image)
    if variants is None:
        variants = [
            ("tone_deep",   [0.88, 0.85, 0.83, 1.0]),
            ("tone_warm",   [0.95, 0.91, 0.88, 1.0]),
            ("tone_mid",    [1.00, 0.99, 0.97, 1.0]),
            ("tone_amber",  [1.06, 1.03, 0.98, 1.0]),
            ("tone_bright", [1.11, 1.08, 1.03, 1.0]),
            ("tone_russet", [0.97, 0.89, 0.85, 1.0]),
        ]
    return [
        trimesh.visual.material.PBRMaterial(
            name=mname,
            baseColorTexture=base_image,
            baseColorFactor=list(rgba),
            roughnessFactor=roughness,
            metallicFactor=metallic,
            doubleSided=double_sided,
        )
        for mname, rgba in variants
    ]


def deterministic_board_seed(name: str) -> tuple:
    """Return deterministic ((u_offset, v_offset), hash_int) for per-board texture variation."""
    h = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    return (float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))), h


def lumber_aligned_uv(
    verts: np.ndarray,
    faces: np.ndarray,
    grain_axis=(0.0, 1.0, 0.0),
    tile_across: float = 8.5,
    tile_len: float = 28.0,
    uv_offset: tuple = (0.0, 0.0),
) -> np.ndarray:
    """
    Compute per-triangle-vertex UVs with texture V (grain direction) strictly aligned along
    any 3D `grain_axis` (vertical for posts/pickets, horizontal X/Z for rails/beams/shelves,
    or exact slope vector for mitered rafters & diagonal struts) plus cross-section end-grain UVs.
    """
    if isinstance(grain_axis, str):
        axis_map = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        grain_axis = axis_map[grain_axis.lower()]
    g = np.asarray(grain_axis, dtype=np.float64)
    g = g / max(np.linalg.norm(g), 1e-8)

    tv = verts[faces]  # (F, 3, 3)
    n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)

    uv = np.zeros((len(faces), 3, 2), dtype=np.float32)
    dot_ng = np.abs(np.sum(n * g[None, :], axis=1))
    side_mask = dot_ng < 0.72

    if np.any(side_mask):
        ns = n[side_mask]
        t = np.cross(np.broadcast_to(g, ns.shape), ns)
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)
        pts = tv[side_mask]
        uv[side_mask, :, 0] = np.sum(pts * t[:, None, :], axis=2) / tile_across + uv_offset[0]
        uv[side_mask, :, 1] = np.sum(pts * g[None, None, :], axis=2) / tile_len + uv_offset[1]

    end_mask = ~side_mask
    if np.any(end_mask):
        ref = np.array([0.0, 1.0, 0.0]) if abs(g[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(ref, g)
        e1 /= max(np.linalg.norm(e1), 1e-8)
        e2 = np.cross(g, e1)
        pts = tv[end_mask]
        uv[end_mask, :, 0] = np.sum(pts * e1[None, None, :], axis=2) / 3.2 + uv_offset[0]
        uv[end_mask, :, 1] = np.sum(pts * e2[None, None, :], axis=2) / 3.2 + uv_offset[1]

    return uv.reshape(-1, 2)


def apply_box_uv_and_mat(
    mesh: trimesh.Trimesh,
    mat,
    tile_u: float = 36.0,
    tile_v: float = 36.0,
) -> trimesh.Trimesh:
    """Assign clean tri-planar architectural UVs (horizontal faces run along Z) and shared PBRMaterial."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    tv = v[f].reshape(-1, 3)
    nf = np.arange(len(tv), dtype=np.int64).reshape(-1, 3)
    e1 = tv[1::3] - tv[0::3]
    e2 = tv[2::3] - tv[0::3]
    nrm = np.cross(e1, e2)
    uv = np.zeros((len(tv), 2), dtype=np.float32)
    for fi in range(len(nf)):
        an = np.abs(nrm[fi])
        pts = tv[fi * 3 : fi * 3 + 3]
        if an[1] >= an[0] and an[1] >= an[2]:
            uv[fi * 3 : fi * 3 + 3, 0] = pts[:, 0] / tile_u
            uv[fi * 3 : fi * 3 + 3, 1] = pts[:, 2] / tile_v
        elif an[0] >= an[2]:
            uv[fi * 3 : fi * 3 + 3, 0] = pts[:, 2] / tile_u
            uv[fi * 3 : fi * 3 + 3, 1] = pts[:, 1] / tile_v
        else:
            uv[fi * 3 : fi * 3 + 3, 0] = pts[:, 0] / tile_u
            uv[fi * 3 : fi * 3 + 3, 1] = pts[:, 1] / tile_v
    out = trimesh.Trimesh(vertices=tv, faces=nf, process=False)
    out.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    return out


def colorize_mesh(mesh: trimesh.Trimesh, rgba_255) -> trimesh.Trimesh:
    """Assign uniform per-vertex RGBA colors so multi-tone solid parts merge cleanly into 1 mesh."""
    m = mesh.copy()
    col = np.array(rgba_255, dtype=np.uint8)
    if len(col) == 3:
        col = np.append(col, 255)
    vc = np.tile(col, (len(m.vertices), 1))
    m.visual = trimesh.visual.ColorVisuals(mesh=m, vertex_colors=vc)
    return m


def merge_parts(parts: list) -> trimesh.Trimesh:
    if len(parts) == 1:
        return parts[0]
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# Coordinate-Safe 3D Primitives (Architectural, Woodworking & Mechanical)
# ---------------------------------------------------------------------------

def make_box(x0, y0, z0, x1, y1, z1, mat=None, tile_u=36.0, tile_v=36.0, rgba_255=None) -> trimesh.Trimesh:
    dx, dy, dz = max(1e-3, x1 - x0), max(1e-3, y1 - y0), max(1e-3, z1 - z0)
    m = trimesh.creation.box(extents=[dx, dy, dz])
    m.apply_translation([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
    if rgba_255 is not None:
        return colorize_mesh(m, rgba_255)
    if mat is not None:
        return apply_box_uv_and_mat(m, mat, tile_u, tile_v)
    return m


def make_wood_box(
    x0,
    y0,
    z0,
    x1,
    y1,
    z1,
    mat,
    grain_axis="y",
    tile_across: float = 16.0,
    tile_len: float = 36.0,
    uv_offset: tuple = (0.0, 0.0),
) -> trimesh.Trimesh:
    """Create an axis-aligned wood board with texture V grain running strictly along `grain_axis`."""
    dx, dy, dz = max(1e-3, x1 - x0), max(1e-3, y1 - y0), max(1e-3, z1 - z0)
    m = trimesh.creation.box(extents=[dx, dy, dz])
    m.apply_translation([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
    verts = np.asarray(m.vertices, dtype=np.float64)
    faces = np.asarray(m.faces, dtype=np.int64)
    tri_v = verts[faces].reshape(-1, 3)
    new_f = np.arange(len(tri_v), dtype=np.int64).reshape(-1, 3)
    uv = lumber_aligned_uv(verts, faces, grain_axis=grain_axis, tile_across=tile_across, tile_len=tile_len, uv_offset=uv_offset)
    out = trimesh.Trimesh(vertices=tri_v, faces=new_f, process=False)
    out.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    return out


def make_cylinder_axis(
    center_xyz,
    axis: str,
    radius: float,
    height: float,
    sections: int = 18,
    mat=None,
    rgba_255=None,
) -> trimesh.Trimesh:
    """Create a cylinder aligned explicitly along 'x', 'y', or 'z' (avoids trimesh's +Z default trap)."""
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    ax = axis.lower()
    if ax == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    elif ax == "y":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    m.apply_translation(center_xyz)
    if rgba_255 is not None:
        return colorize_mesh(m, rgba_255)
    if mat is not None:
        return apply_box_uv_and_mat(m, mat, 24.0, 24.0)
    return m


def make_y_cylinder(
    radius: float,
    height: float,
    center_xyz,
    sections: int = 18,
    mat=None,
    rgba_255=None,
) -> trimesh.Trimesh:
    """Create a vertical cylinder aligned strictly along +Y."""
    return make_cylinder_axis(center_xyz, "y", radius=radius, height=height, sections=sections, mat=mat, rgba_255=rgba_255)


def make_annulus_axis(
    center_xyz,
    axis: str,
    r_outer: float,
    r_inner: float,
    height: float,
    sections: int = 18,
    mat=None,
    rgba_255=None,
) -> trimesh.Trimesh:
    """Create a hollow tube / washer / gland aligned along 'x', 'y', or 'z'."""
    m = trimesh.creation.annulus(r_min=r_inner, r_max=r_outer, height=height, sections=sections)
    ax = axis.lower()
    if ax == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    elif ax == "y":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    m.apply_translation(center_xyz)
    if rgba_255 is not None:
        return colorize_mesh(m, rgba_255)
    if mat is not None:
        return apply_box_uv_and_mat(m, mat, 24.0, 24.0)
    return m


def make_oriented_box(
    p0_xz,
    p1_xz,
    y0: float,
    y1: float,
    offset_in_0: float,
    offset_in_1: float,
    interior_ref_xz=(0.0, 0.0),
    inward_n_xz=None,
    mat=None,
) -> trimesh.Trimesh:
    """Create a rectangular prism aligned along wall segment p0_xz -> p1_xz, offset inward toward `interior_ref_xz`."""
    p0 = np.array(p0_xz, dtype=np.float64)
    p1 = np.array(p1_xz, dtype=np.float64)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    t = d / max(L, 1e-8)
    if inward_n_xz is None:
        n = np.array([t[1], -t[0]], dtype=np.float64)
        mid = 0.5 * (p0 + p1)
        if np.dot(np.asarray(interior_ref_xz, dtype=np.float64) - mid, n) < 0:
            n = -n
    else:
        n = np.asarray(inward_n_xz, dtype=np.float64)
        n /= np.linalg.norm(n)

    thick = max(1e-3, offset_in_1 - offset_in_0)
    h = max(1e-3, y1 - y0)
    box = trimesh.creation.box(extents=[L, h, thick])
    cx, cz = 0.5 * (p0 + p1) + n * (0.5 * (offset_in_0 + offset_in_1))
    cy = 0.5 * (y0 + y1)
    t3 = np.array([t[0], 0.0, t[1]])
    u3 = np.array([0.0, 1.0, 0.0])
    n3 = np.array([n[0], 0.0, n[1]])
    if np.linalg.det(np.column_stack([t3, u3, n3])) < 0:
        t3 = -t3
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = t3, u3, n3, [cx, cy, cz]
    box.apply_transform(T)
    if mat is not None:
        box = apply_box_uv_and_mat(box, mat, 36.0, 36.0)
    return box


def make_lathe(
    profile_ry: list,
    sections: int = 24,
    mat=None,
    rgba_255=None,
    center_xyz=(0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    """Revolve a 2D [(radius, y_local), ...] profile around +Y (vases, urn pots, pedestals, shades)."""
    verts, faces = [], []
    n_p = len(profile_ry)
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    for r, y in profile_ry:
        for s in range(sections):
            verts.append([r * cos_a[s], y, r * sin_a[s]])

    for k in range(n_p - 1):
        for s in range(sections):
            s_next = (s + 1) % sections
            i00, i10 = k * sections + s, k * sections + s_next
            i11, i01 = (k + 1) * sections + s_next, (k + 1) * sections + s
            faces.append([i00, i01, i11])
            faces.append([i00, i11, i10])

    if profile_ry[0][0] > 1e-4:
        c_idx = len(verts)
        verts.append([0.0, profile_ry[0][1], 0.0])
        for s in range(sections):
            faces.append([c_idx, s, (s + 1) % sections])
    if profile_ry[-1][0] > 1e-4:
        c_idx = len(verts)
        verts.append([0.0, profile_ry[-1][1], 0.0])
        top_off = (n_p - 1) * sections
        for s in range(sections):
            faces.append([c_idx, top_off + (s + 1) % sections, top_off + s])

    m = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=False)
    m.apply_translation(center_xyz)
    if rgba_255 is not None:
        return colorize_mesh(m, rgba_255)
    if mat is not None:
        return apply_box_uv_and_mat(m, mat, 24.0, 24.0)
    return m


def make_tube_along_path(
    pts: np.ndarray,
    radii: np.ndarray,
    sections: int = 8,
    mat=None,
    rgba_255=None,
) -> trimesh.Trimesh:
    """Parallel-transported circular tube along any 3D polyline (lamp necks, branches, rods)."""
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = len(pts)
    verts, faces = [], []
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)

    prev_u = None
    for i in range(n):
        t = (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == n - 1 else (pts[i + 1] - pts[i - 1]))
        t = t / max(np.linalg.norm(t), 1e-8)
        if prev_u is None:
            ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
            u = np.cross(t, ref)
            u /= max(np.linalg.norm(u), 1e-8)
        else:
            u = prev_u - np.dot(prev_u, t) * t
            un = np.linalg.norm(u)
            if un < 1e-6:
                ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
                u = np.cross(t, ref)
                u /= max(np.linalg.norm(u), 1e-8)
            else:
                u /= un
        v = np.cross(t, u)
        prev_u = u
        r = radii[i]
        for a in angles:
            verts.append(pts[i] + r * (math.cos(a) * u + math.sin(a) * v))

    for i in range(n - 1):
        for s in range(sections):
            sn = (s + 1) % sections
            i00, i10 = i * sections + s, i * sections + sn
            i11, i01 = (i + 1) * sections + sn, (i + 1) * sections + s
            faces.append([i00, i10, i11])
            faces.append([i00, i11, i01])

    c0 = len(verts)
    verts.append(pts[0])
    for s in range(sections):
        faces.append([c0, (s + 1) % sections, s])
    c1 = len(verts)
    verts.append(pts[-1])
    off = (n - 1) * sections
    for s in range(sections):
        faces.append([c1, off + s, off + (s + 1) % sections])

    m = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=False)
    if rgba_255 is not None:
        return colorize_mesh(m, rgba_255)
    if mat is not None:
        return apply_box_uv_and_mat(m, mat, 16.0, 16.0)
    return m


def make_cyl_between(p0, p1, r0, r1=None, sections=10, mat=None, rgba_255=None) -> trimesh.Trimesh:
    if r1 is None:
        r1 = r0
    return make_tube_along_path(
        np.array([p0, p1], dtype=np.float64),
        np.array([r0, r1], dtype=np.float64),
        sections=sections,
        mat=mat,
        rgba_255=rgba_255,
    )


def make_polyline_cable(points: list, radius: float, sections: int = 12, mat=None, rgba_255=None) -> trimesh.Trimesh:
    """Build a routed wire, cable, or conduit along 3D waypoints with rounded sphere elbow joints."""
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    parts = []
    for a, b in zip(pts[:-1], pts[1:]):
        if np.linalg.norm(b - a) > 1e-4:
            parts.append(make_cyl_between(a, b, radius, radius, sections=sections))
    for p in pts[1:-1]:
        sph = trimesh.creation.icosphere(subdivisions=1, radius=radius * 1.02)
        sph.apply_translation(p)
        parts.append(sph)
    m = merge_parts(parts)
    if rgba_255 is not None:
        return colorize_mesh(m, rgba_255)
    if mat is not None:
        return apply_box_uv_and_mat(m, mat, 16.0, 16.0)
    return m


def make_beveled_cushion(
    dx: float,
    dy: float,
    dz: float,
    mat=None,
    rgba_255=None,
    tile: float = 24.0,
    round_exp: float = 0.32,
    top_puff: float = 0.52,
) -> trimesh.Trimesh:
    """Create a plump rounded-edge squircle upholstery cushion or soft-cornered housing centered at origin."""
    rings_y = [
        (-0.50 * dy, 0.84),
        (-0.36 * dy, 0.96),
        (0.00 * dy, 1.00),
        (0.36 * dy, 0.96),
        (0.50 * dy, 0.84),
    ]
    n_seg = 24
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    sx = np.sign(np.cos(thetas)) * (np.abs(np.cos(thetas)) ** round_exp)
    sz = np.sign(np.sin(thetas)) * (np.abs(np.sin(thetas)) ** round_exp)

    verts, faces = [], []
    for yv, sc in rings_y:
        rx, rz = 0.5 * dx * sc, 0.5 * dz * sc
        for i in range(n_seg):
            verts.append([rx * sx[i], yv, rz * sz[i]])

    for k in range(len(rings_y) - 1):
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            i00, i10 = k * n_seg + i, k * n_seg + inext
            i11, i01 = (k + 1) * n_seg + inext, (k + 1) * n_seg + i
            faces.append([i00, i01, i11])
            faces.append([i00, i11, i10])

    cb = len(verts)
    verts.append([0.0, -0.50 * dy, 0.0])
    for i in range(n_seg):
        faces.append([cb, i, (i + 1) % n_seg])
    ct = len(verts)
    verts.append([0.0, top_puff * dy, 0.0])
    toff = (len(rings_y) - 1) * n_seg
    for i in range(n_seg):
        faces.append([ct, toff + (i + 1) % n_seg, toff + i])

    m = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=False)
    if rgba_255 is not None:
        return colorize_mesh(m, rgba_255)
    if mat is not None:
        return apply_box_uv_and_mat(m, mat, tile, tile)
    return m


# ---------------------------------------------------------------------------
# Woodworking Half-Plane Miter Clipping & CAD Mesh Helpers
# ---------------------------------------------------------------------------

def clip_poly_halfplane(pts_xy: list, a: float, b: float, c: float) -> list:
    """Sutherland-Hodgman clip a 2D polygon to half-plane `a*x + b*y + c >= 0`."""
    if len(pts_xy) == 0:
        return []
    out = []
    n = len(pts_xy)
    for i in range(n):
        p0 = np.asarray(pts_xy[i], dtype=np.float64)
        p1 = np.asarray(pts_xy[(i + 1) % n], dtype=np.float64)
        d0 = a * p0[0] + b * p0[1] + c
        d1 = a * p1[0] + b * p1[1] + c
        if d0 >= 0:
            out.append(p0)
            if d1 < 0:
                t = d0 / (d0 - d1)
                out.append(p0 + t * (p1 - p0))
        elif d1 >= 0:
            t = d0 / (d0 - d1)
            out.append(p0 + t * (p1 - p0))
    return out


def oriented_beam_poly(p0_xy, p1_xy, height_perp: float) -> list:
    """Build a 2D rectangular bar polygon spanning p0_xy -> p1_xy with perpendicular depth `height_perp`."""
    p0 = np.array(p0_xy, dtype=np.float64)
    p1 = np.array(p1_xy, dtype=np.float64)
    d = p1 - p0
    u = d / max(np.linalg.norm(d), 1e-8)
    n = np.array([-u[1], u[0]])
    if n[1] < 0:
        n = -n
    hh = height_perp * 0.5
    return [p0 - n * hh, p1 - n * hh, p1 + n * hh, p0 + n * hh]


def extrude_convex_poly_xy(pts_xy: list, z0: float, z1: float) -> tuple:
    """Extrude a convex 2D XY polygon across [z0, z1] into (vertices, faces) for watertight mitered timbers."""
    pts = np.asarray(pts_xy, dtype=np.float64)
    n = len(pts)
    area2 = sum(pts[i, 0] * pts[(i + 1) % n, 1] - pts[(i + 1) % n, 0] * pts[i, 1] for i in range(n))
    if area2 < 0:
        pts = pts[::-1]
    v_back = np.column_stack([pts, np.full(n, z0)])
    v_front = np.column_stack([pts, np.full(n, z1)])
    verts = np.vstack([v_back, v_front])
    faces = []
    for i in range(1, n - 1):
        faces.append([0, i + 1, i])
        faces.append([n, n + i, n + i + 1])
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
    return verts, np.array(faces, dtype=np.int64)


def orient_faces_along(vertices: np.ndarray, faces: np.ndarray, ref_dir) -> np.ndarray:
    """Ensure every triangle in `faces` has normal dot ref_dir >= 0 (consistent outward winding)."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    dots = np.cross(v1 - v0, v2 - v0) @ np.asarray(ref_dir, dtype=np.float64)
    out = faces.copy()
    flip = dots < 0
    if np.any(flip):
        out[flip] = out[flip][:, [0, 2, 1]]
    return out


def slice_mesh_horizontal(geom: trimesh.Trimesh, y_cut: float, min_length: float = 0.25) -> np.ndarray:
    """Slice a Trimesh at horizontal elevation `Y = y_cut` and return Nx2x2 (x, z) wall segments."""
    try:
        segs = trimesh.intersections.mesh_plane(
            geom, plane_normal=[0.0, 1.0, 0.0], plane_origin=[0.0, float(y_cut), 0.0]
        )
    except Exception:
        return np.zeros((0, 2, 2), dtype=float)
    if segs is None or len(segs) == 0:
        return np.zeros((0, 2, 2), dtype=float)
    xz = segs[:, :, [0, 2]]
    lengths = np.linalg.norm(xz[:, 1] - xz[:, 0], axis=1)
    return xz[lengths > min_length]


# ---------------------------------------------------------------------------
# Architectural Trim & Ceiling Cove Sweeps (Any Room Polygon)
# ---------------------------------------------------------------------------

def polygon_inward_miter_offsets(poly_xz: list, dist: float, interior_ref_xz=None) -> list:
    """Offset a closed 2D room polygon inward by `dist` inches with exact corner miters."""
    pts = [np.array(p, dtype=np.float64) for p in poly_xz]
    n_pts = len(pts)
    center = np.mean(pts, axis=0) if interior_ref_xz is None else np.asarray(interior_ref_xz, dtype=np.float64)

    normals = []
    for i in range(n_pts):
        p0, p1 = pts[i], pts[(i + 1) % n_pts]
        d = p1 - p0
        t = d / np.linalg.norm(d)
        n = np.array([t[1], -t[0]])
        if np.dot(center - 0.5 * (p0 + p1), n) < 0:
            n = -n
        normals.append(n)

    out = []
    for i in range(n_pts):
        n_prev, n_curr, p = normals[(i - 1) % n_pts], normals[i], pts[i]
        A = np.vstack([n_prev, n_curr])
        b = np.array([np.dot(n_prev, p) + dist, np.dot(n_curr, p) + dist])
        out.append(np.linalg.solve(A, b) if abs(np.linalg.det(A)) > 1e-6 else (p + n_curr * dist))
    return out


def sweep_profile_around_polygon(
    poly_xz: list,
    profile_dy: list,
    mat,
    interior_ref_xz=None,
    closed_loop: bool = True,
) -> trimesh.Trimesh:
    """
    Sweep a 2D molding/cove cross-section [(inward_dist, y_world), ...] around any
    closed room loop (picture rail, curved plaster cove) or open wall polyline
    (baseboard broken at doorways) with exact mitered corners.
    """
    pts = [np.array(p, dtype=np.float64) for p in poly_xz]
    center = np.mean(pts, axis=0) if interior_ref_xz is None else np.asarray(interior_ref_xz, dtype=np.float64)

    rings = []
    for d, y in profile_dy:
        if closed_loop:
            offs = polygon_inward_miter_offsets(poly_xz, d, interior_ref_xz=center)
        else:
            normals = []
            for i in range(len(pts) - 1):
                dv = pts[i + 1] - pts[i]
                t = dv / np.linalg.norm(dv)
                n = np.array([t[1], -t[0]])
                if np.dot(center - 0.5 * (pts[i] + pts[i + 1]), n) < 0:
                    n = -n
                normals.append(n)
            offs = [pts[0] + normals[0] * d]
            for i in range(1, len(pts) - 1):
                A = np.vstack([normals[i - 1], normals[i]])
                b = np.array([np.dot(normals[i - 1], pts[i]) + d, np.dot(normals[i], pts[i]) + d])
                offs.append(np.linalg.solve(A, b) if abs(np.linalg.det(A)) > 1e-6 else pts[i] + normals[i] * d)
            offs.append(pts[-1] + normals[-1] * d)
        rings.append([(p[0], y, p[1]) for p in offs])

    verts, faces = [], []
    n_p = len(profile_dy)
    n_s = len(poly_xz)
    n_edges = n_s if closed_loop else (n_s - 1)

    for e in range(n_edges):
        i0, i1 = e, (e + 1) % n_s
        for k in range(n_p - 1):
            b = len(verts)
            verts.extend([rings[k][i0], rings[k][i1], rings[k + 1][i1], rings[k + 1][i0]])
            faces.append([b, b + 1, b + 2])
            faces.append([b, b + 2, b + 3])

    if not closed_loop and n_p >= 3:
        for end_idx, flip in [(0, False), (n_s - 1, True)]:
            b = len(verts)
            for k in range(n_p):
                verts.append(rings[k][end_idx])
            for k in range(1, n_p - 1):
                faces.append([b, b + k + 1, b + k] if flip else [b, b + k, b + k + 1])

    m = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=False)
    return apply_box_uv_and_mat(m, mat, 36.0, 36.0)


def build_coved_ceiling(poly_xz: list, y_ceil: float, mat_ceil, cove_radius: float = 10.5, n_arc: int = 24, interior_ref_xz=None) -> trimesh.Trimesh:
    """Build a smooth 24-segment quarter-circle plaster cove + flat ceiling cap."""
    y_cove_bot = y_ceil - cove_radius
    cove_profile = [
        (0.05 + cove_radius * (1.0 - math.cos(0.5 * math.pi * k / n_arc)), y_cove_bot + cove_radius * math.sin(0.5 * math.pi * k / n_arc))
        for k in range(n_arc + 1)
    ]
    cove_m = sweep_profile_around_polygon(poly_xz, cove_profile, mat_ceil, interior_ref_xz=interior_ref_xz, closed_loop=True)
    inner_pts = polygon_inward_miter_offsets(poly_xz, cove_radius + 0.05, interior_ref_xz=interior_ref_xz)
    ctr = np.mean(inner_pts, axis=0) if interior_ref_xz is None else np.asarray(interior_ref_xz, dtype=np.float64)
    c_verts = [[ctr[0], y_ceil - 0.02, ctr[1]]] + [[pt[0], y_ceil - 0.02, pt[1]] for pt in inner_pts]
    c_faces = [[0, 1 + i, 1 + ((i + 1) % len(inner_pts))] for i in range(len(inner_pts))]
    cap_m = apply_box_uv_and_mat(
        trimesh.Trimesh(vertices=np.array(c_verts, dtype=np.float64), faces=np.array(c_faces, dtype=np.int64), process=False),
        mat_ceil, 48.0, 48.0,
    )
    return merge_parts([cove_m, cap_m])


def build_craftsman_picture_rail(poly_xz: list, y_top: float, mat_trim, interior_ref_xz=None) -> trimesh.Trimesh:
    """Build a continuous 1.7"-tall molded picture rail directly beneath `y_top`."""
    y0 = y_top - 1.70
    profile = [
        (0.05, y0), (0.65, y0), (0.75, y0 + 0.35), (0.55, y0 + 0.65),
        (0.92, y0 + 1.05), (0.92, y0 + 1.45), (0.62, y_top), (0.05, y_top),
    ]
    return sweep_profile_around_polygon(poly_xz, profile, mat_trim, interior_ref_xz=interior_ref_xz, closed_loop=True)


def build_craftsman_baseboard(open_poly_xz: list, y_floor: float, mat_trim, interior_ref_xz=None, height: float = 8.0) -> trimesh.Trimesh:
    """Build a two-part baseboard (flat plinth + ogee cap) along an open wall polyline."""
    s = height / 8.0
    profile = [
        (0.05, y_floor + 0.04),
        (0.82, y_floor + 0.04),
        (0.82, y_floor + 6.20 * s),
        (1.08, y_floor + 6.55 * s),
        (1.00, y_floor + 7.05 * s),
        (1.22, y_floor + 7.55 * s),
        (1.18, y_floor + 8.00 * s),
        (0.05, y_floor + 8.00 * s),
    ]
    return sweep_profile_around_polygon(open_poly_xz, profile, mat_trim, interior_ref_xz=interior_ref_xz, closed_loop=False)


# ---------------------------------------------------------------------------
# Reference-Photo Texture & Visual Comparison Utilities
# ---------------------------------------------------------------------------

def make_seamless_tile(patch_rgb: np.ndarray, size: int = 512, level_sigma: float = 35.0) -> np.ndarray:
    """Level lighting gradients and cross-fade a photo swatch into a seamless square tile."""
    import cv2

    pf = patch_rgb.astype(np.float32)
    if level_sigma > 0:
        blur = cv2.GaussianBlur(pf, (0, 0), sigmaX=level_sigma)
        pf = np.clip(pf - blur + pf.mean(axis=(0, 1), keepdims=True), 0, 255)
    img = cv2.resize(pf, (size, size), interpolation=cv2.INTER_AREA)
    half = size // 2
    shifted = np.roll(np.roll(img, half, axis=0), half, axis=1)
    y = np.linspace(0, 1, size, dtype=np.float32)
    w1 = 1.0 - np.abs(2.0 * y - 1.0)
    w2d = np.clip((w1[:, None] * w1[None, :])[:, :, None] * 1.4 - 0.2, 0.0, 1.0)
    return np.clip(img * w2d + shifted * (1.0 - w2d), 0, 255).astype(np.uint8)


def rectify_wall_art_from_photo(
    photo_path: str,
    out_path: str,
    corners_tl_tr_br_bl: list,
    out_size: tuple = (840, 600),
    brightness: float = 1.06,
    contrast: float = 1.05,
) -> str:
    """Perspective-rectify a rectangular painting/artwork from a reference photo into a JPEG texture."""
    import cv2

    src = cv2.imread(photo_path)
    pts_src = np.array(corners_tl_tr_br_bl, dtype=np.float32)
    out_w, out_h = out_size
    pts_dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(src, M, (out_w, out_h), flags=cv2.INTER_CUBIC)
    img = Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
    if brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path, "JPEG", quality=92)
    return out_path


def generate_mirror_reflection_texture(out_path: str, size: int = 512) -> str:
    """Generate a luminous diagonal-sheen reflective mirror glass JPEG texture for CPU raycasting."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    top_col = np.array([228.0, 236.0, 242.0], dtype=np.float32)
    mid_col = np.array([212.0, 214.0, 208.0], dtype=np.float32)
    bot_col = np.array([182.0, 174.0, 162.0], dtype=np.float32)
    m_grad = np.where(
        v < 0.55,
        top_col * (1.0 - v / 0.55) + mid_col * (v / 0.55),
        mid_col * (1.0 - (v - 0.55) / 0.45) + bot_col * ((v - 0.55) / 0.45),
    )
    diag = np.exp(-(((u * 0.8 + v * 0.55) - 0.58) ** 2) / 0.018) * 28.0
    diag2 = np.exp(-(((u * 0.8 + v * 0.55) - 0.82) ** 2) / 0.008) * 16.0
    mir = np.clip(m_grad + (diag + diag2)[:, :, None], 140, 252).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(mir).save(out_path, "JPEG", quality=92)
    return out_path


def _paste_swatch(canvas: Image.Image, draw: ImageDraw.Draw, swatch_path, x: int, y: int, sw_w: int, sw_h: int, border: int = 2):
    """Draw a material swatch (or split dual swatch when swatch_path is a (path_a, path_b) tuple)."""
    if not swatch_path:
        return
    if isinstance(swatch_path, tuple):
        p1, p2 = swatch_path
        half = sw_w // 2
        draw.rectangle([x - border, y - border, x + sw_w + border, y + sw_h + border], fill=(212, 170, 78))
        if p1 and os.path.exists(p1):
            s1 = Image.open(p1).convert("RGB").crop((0, 0, 512, 512)).rotate(90, expand=True).resize((half, sw_h), Image.LANCZOS)
            canvas.paste(s1, (x, y))
        if p2 and os.path.exists(p2):
            s2 = Image.open(p2).convert("RGB").crop((0, 0, 512, 512)).rotate(90, expand=True).resize((sw_w - half, sw_h), Image.LANCZOS)
            canvas.paste(s2, (x + half, y))
    elif os.path.exists(swatch_path):
        im_s = Image.open(swatch_path).convert("RGB")
        crop_side = min(im_s.width, im_s.height, 512)
        sw = im_s.crop((0, 0, crop_side, crop_side)).rotate(90, expand=True).resize((sw_w, sw_h), Image.LANCZOS)
        draw.rectangle([x - border, y - border, x + sw_w + border, y + sw_h + border], fill=(212, 170, 78))
        canvas.paste(sw, (x, y))


def make_side_by_side_comparison(
    ref_path: str,
    render_path: str,
    title: str,
    out_path: str,
    target_h: int = 560,
    quality: int = 84,
) -> str:
    """Create a labeled Reference Photo (Left) vs. 3D Model Render (Right) comparison JPEG."""
    ref_im = Image.open(ref_path).convert("RGB")
    ren_im = Image.open(render_path).convert("RGB")
    rw = int(round(ref_im.width * (target_h / float(ref_im.height))))
    nw = int(round(ren_im.width * (target_h / float(ren_im.height))))
    ref_r = ref_im.resize((rw, target_h), Image.LANCZOS)
    ren_r = ren_im.resize((nw, target_h), Image.LANCZOS)

    pad, hdr = 12, 42
    canvas = Image.new("RGB", (rw + nw + pad * 3, target_h + hdr + pad * 2), (22, 26, 34))
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub = _load_font(17, True), _load_font(14, True)
    draw.text((pad, 11), title, font=f_title, fill=(241, 245, 249))
    canvas.paste(ref_r, (pad, hdr))
    canvas.paste(ren_r, (pad * 2 + rw, hdr))

    for bx, label, col in [(pad + 10, "REFERENCE PHOTO", (15, 23, 42)), (pad * 2 + rw + 10, "3D MODEL RENDER", (14, 116, 144))]:
        tb = draw.textbbox((0, 0), label, font=f_sub)
        tw, th_b = tb[2] - tb[0], tb[3] - tb[1]
        draw.rounded_rectangle([bx, hdr + 10, bx + tw + 16, hdr + 10 + th_b + 10], radius=5, fill=col)
        draw.text((bx + 8, hdr + 14), label, font=f_sub, fill=(255, 255, 255))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, "JPEG", quality=quality)
    return out_path


def make_comparison_mosaic(image_paths: list, out_path: str, cols: int = 2, cell_w: int = 640, cell_h: int = 270) -> str:
    """Stitch multiple comparison JPEGs into a single <200 KB contact mosaic for fast low-payload audits."""
    rows = max(1, math.ceil(len(image_paths) / float(cols)))
    mosaic = Image.new("RGB", (cell_w * cols + 4 * (cols + 1), cell_h * rows + 4 * (rows + 1)), (18, 22, 28))
    for idx, p in enumerate(image_paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell_w, cell_h), Image.LANCZOS)
        x = (idx % cols) * (cell_w + 4) + 4 + (cell_w - im.width) // 2
        y = (idx // cols) * (cell_h + 4) + 4 + (cell_h - im.height) // 2
        mosaic.paste(im, (x, y))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    mosaic.save(out_path, "JPEG", quality=82)
    return out_path


def make_option_card(
    img_left: str,
    img_right: str,
    title: str,
    subtitle: str,
    out_path: str,
    swatch_path=None,
    panel_size: tuple = (640, 480),
) -> str:
    """Create a 2-angle design option review card with title, subtitle, and optional material swatch inset."""
    pw, ph = panel_size
    im_l = Image.open(img_left).convert("RGB").resize((pw, ph), Image.LANCZOS)
    im_r = Image.open(img_right).convert("RGB").resize((pw, ph), Image.LANCZOS)
    pad, hdr = 12, 62
    W = pw * 2 + pad * 3
    H = ph + hdr + pad * 2
    canvas = Image.new("RGB", (W, H), (22, 26, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), title, font=_load_font(19, True), fill=(248, 250, 252))
    draw.text((pad, 36), subtitle, font=_load_font(13, False), fill=(148, 163, 184))
    _paste_swatch(canvas, draw, swatch_path, W - pad - 132, 10, 132, 42, border=2)
    canvas.paste(im_l, (pad, hdr))
    canvas.paste(im_r, (pad * 2 + pw, hdr))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, "JPEG", quality=86)
    return out_path


def make_option_grid(option_thumbs: list, out_path: str, cols: int = 2) -> str:
    """
    Build a labeled multi-option comparison grid (2x2, 3x2, etc.).
    `option_thumbs`: list of `(label, img_path)` or `(label, img_path, swatch_path)` tuples.
    """
    cw, ch = (560, 420) if cols >= 3 else (640, 480)
    rows = max(1, (len(option_thumbs) + cols - 1) // cols)
    pad, lbl_h = 10, 36
    W = cw * cols + pad * (cols + 1)
    H = (ch + lbl_h) * rows + pad * (rows + 1)
    canvas = Image.new("RGB", (W, H), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(15 if cols >= 3 else 16, True)
    for idx, entry in enumerate(option_thumbs):
        label, path = entry[0], entry[1]
        swatch_path = entry[2] if len(entry) > 2 else None
        im = Image.open(path).convert("RGB").resize((cw, ch), Image.LANCZOS)
        x = pad + (idx % cols) * (cw + pad)
        y = pad + (idx // cols) * (ch + lbl_h + pad)
        draw.rectangle([x, y, x + cw, y + lbl_h], fill=(30, 41, 59))
        draw.text((x + 10, y + 9), label, font=font, fill=(248, 250, 252))
        _paste_swatch(canvas, draw, swatch_path, x + cw - 84 - 8, y + 6, 84, 24, border=1)
        canvas.paste(im, (x, y + lbl_h))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, "JPEG", quality=86)
    return out_path


# ---------------------------------------------------------------------------
# Generic Room Envelope CAD Inspector (For Projects with floor_plan_zones.json)
# ---------------------------------------------------------------------------

def _transform_xz(x: float, z: float, x_offset: float = 0.0, flip_x: bool = False, flip_z: bool = False) -> tuple:
    nx = (x_offset - float(x)) if flip_x else (x_offset + float(x))
    nz = (-float(z)) if flip_z else float(z)
    return (nx, nz)


def inspect_room_envelope(
    zones_json_path: str,
    glb_path: str,
    room_name: str,
    y_range: tuple = None,
    x_offset: float = 0.0,
    flip_x: bool = False,
    flip_z: bool = False,
) -> dict:
    """
    Look up `room_name` in a project's `floor_plan_zones.json`, optionally transform its
    polygon & doors into the target GLB frame, and scan vertex Y-elevations across meshes
    intersecting the room footprint in `glb_path`.
    """
    with open(zones_json_path, "r", encoding="utf-8") as f:
        zones = json.load(f)

    room = None
    level = None
    for lv_name, lv_data in zones.get("levels", {}).items():
        for r in lv_data.get("rooms", []):
            if r["name"].lower() == room_name.lower():
                room = r
                level = lv_name
                break
        if room:
            break
    if room is None:
        avail = [r["name"] for lv in zones.get("levels", {}).values() for r in lv.get("rooms", [])]
        raise ValueError(f"Room '{room_name}' not found. Available: {avail}")

    poly_glb = [_transform_xz(x, z, x_offset=x_offset, flip_x=flip_x, flip_z=flip_z) for x, z in room["polygon_xz"]]
    xs = [p[0] for p in poly_glb]
    zs = [p[1] for p in poly_glb]
    x_min, x_max = min(xs) - 3.0, max(xs) + 3.0
    z_min, z_max = min(zs) - 3.0, max(zs) + 3.0

    doors_glb = []
    for d in zones["levels"][level].get("doors", []):
        if any(room["name"].lower() == b.lower() for b in d.get("between", [])):
            doors_glb.append({
                "between": d["between"],
                "kind": d.get("kind"),
                "width_in": d.get("width_in"),
                "hinge_xz": _transform_xz(*d["hinge_xz"], x_offset=x_offset, flip_x=flip_x, flip_z=flip_z),
                "tip_xz": _transform_xz(*d["tip_xz"], x_offset=x_offset, flip_x=flip_x, flip_z=flip_z),
            })

    y_levels = {}
    if glb_path and os.path.exists(glb_path):
        scene = trimesh.load(glb_path, force="scene")
        for nm in scene.graph.nodes_geometry:
            T, gn = scene.graph[nm]
            g = scene.geometry[gn].copy()
            g.apply_transform(T)
            v = g.vertices
            m = (v[:, 0] >= x_min) & (v[:, 0] <= x_max) & (v[:, 2] >= z_min) & (v[:, 2] <= z_max)
            if y_range is not None:
                m &= (v[:, 1] >= y_range[0]) & (v[:, 1] <= y_range[1])
            if m.sum():
                y_levels[nm] = [float(y) for y in np.unique(np.round(v[m, 1], 1))[:12]]

    return {
        "room": room["name"],
        "level": level,
        "area_sqft": room.get("area_sqft"),
        "polygon_xz": [[round(p[0], 2), round(p[1], 2)] for p in poly_glb],
        "bbox_xz": [round(min(xs), 2), round(min(zs), 2), round(max(xs), 2), round(max(zs), 2)],
        "width_x_in": round(max(xs) - min(xs), 2),
        "depth_z_in": round(max(zs) - min(zs), 2),
        "doors": doors_glb,
        "cad_y_levels": y_levels,
    }


def _cli():
    p = argparse.ArgumentParser(description="Interior 3D room envelope helper CLI")
    sub = p.add_subparsers(dest="cmd")

    p_ins = sub.add_parser("inspect-room", help="Inspect room polygon, doors, and CAD elevations")
    p_ins.add_argument("zones_json", help="Path to floor_plan_zones.json")
    p_ins.add_argument("model_glb", help="Path to reference model.glb")
    p_ins.add_argument("room_name", help="Room name from floor_plan_zones.json")
    p_ins.add_argument("--x-offset", type=float, default=0.0)
    p_ins.add_argument("--flip-x", action="store_true")
    p_ins.add_argument("--flip-z", action="store_true")

    p_ls = sub.add_parser("list-rooms", help="List all rooms in a floor_plan_zones.json")
    p_ls.add_argument("zones_json", help="Path to floor_plan_zones.json")
    p_ls.add_argument("--x-offset", type=float, default=0.0)
    p_ls.add_argument("--flip-x", action="store_true")
    p_ls.add_argument("--flip-z", action="store_true")

    args = p.parse_args()
    if args.cmd == "inspect-room":
        print(json.dumps(
            inspect_room_envelope(
                args.zones_json, args.model_glb, args.room_name,
                x_offset=args.x_offset, flip_x=args.flip_x, flip_z=args.flip_z,
            ),
            indent=2,
        ))
    elif args.cmd == "list-rooms":
        with open(args.zones_json, "r", encoding="utf-8") as f:
            zones = json.load(f)
        for lv, data in zones.get("levels", {}).items():
            print(f"\n=== {lv} ===")
            for r in data.get("rooms", []):
                pts = [_transform_xz(x, z, x_offset=args.x_offset, flip_x=args.flip_x, flip_z=args.flip_z) for x, z in r["polygon_xz"]]
                xs, zs = [pt[0] for pt in pts], [pt[1] for pt in pts]
                area = r.get("area_sqft", 0.0)
                print(f"  {r['name']:26s} area={area:5.1f} sqft  X[{min(xs):6.1f},{max(xs):6.1f}] Z[{min(zs):6.1f},{max(zs):6.1f}]")
    else:
        p.print_help()


if __name__ == "__main__":
    _cli()
