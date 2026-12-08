#!/usr/bin/env python3
"""
Pure-Python Headless 3D & SVG Renderer (Zero Chrome / Zero GUI / Zero Display Server).

Features:
- Open3D CPU RaycastingScene for .glb, .gltf, .obj, .stl, .ply, or in-memory Trimesh scenes
- Full world transform resolution via trimesh.Scene.dump(concatenate=False)
- Double-sided lighting by default (handles mixed face windings in CAD .obj exports cleanly)
- Per-face colors, PBR materials, AND barycentric UV texture lookup
- Multi-layer front-to-back alpha ray-peeling for translucent glass & code clearance overlays
- Depth/normal architectural edge lines + configurable SSAA supersampling
- 3D-to-2D projected callouts/dimension lines & 2D title/legend HUD rendering via Pillow
- Pure-Python SVG-to-PNG rasterization via resvg_py
- Orthographic 1-inch exterior wall envelope ray-caster (scan_exterior_wall_envelope)
"""

import os
import sys
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh
import open3d as o3d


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


def _load_font(size: int, bold: bool = False):
    """Loads a clean sans-serif TrueType font across macOS/Linux/Windows with fallback."""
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


def _normalize_rgba_array(arr: np.ndarray) -> np.ndarray:
    """Converts float [0..1] or uint8 RGB/RGBA array to shape (N, 4) uint8."""
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.dtype.kind == "f" and np.max(arr) <= 1.0 + 1e-5:
        arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[1] == 3:
        alpha = np.full((arr.shape[0], 1), 255, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=1)
    return arr[:, :4]


def _extract_geometry_appearance(mesh: trimesh.Trimesh) -> dict:
    """
    Extracts per-face RGBA, uniform RGBA, optional UV texture map, and transparency
    status from a Trimesh object (supporting ColorVisuals, TextureVisuals, PBRMaterial).
    """
    default_rgba = np.array([180, 180, 190, 255], dtype=np.uint8)
    vis = getattr(mesh, "visual", None)
    num_faces = len(mesh.faces)
    tex_arr = None
    uvs = None
    face_rgba = None
    uniform_rgba = default_rgba.copy()
    is_transparent = False

    if vis is None:
        return {
            "face_rgba": None,
            "uniform_rgba": uniform_rgba,
            "tex_arr": None,
            "uvs": None,
            "faces": mesh.faces,
            "is_transparent": False,
        }

    try:
        kind = getattr(vis, "kind", None)
        mat = getattr(vis, "material", None)

        # Resolve base material color/opacity if present
        mat_alpha = 255
        if mat is not None:
            base = getattr(mat, "baseColorFactor", None)
            if base is not None and len(base) >= 3:
                uniform_rgba = _normalize_rgba_array(np.asarray(base, dtype=np.float32))[0]
                mat_alpha = int(uniform_rgba[3])
            else:
                diffuse = getattr(mat, "diffuse", None)
                if diffuse is not None and len(diffuse) >= 3:
                    uniform_rgba = _normalize_rgba_array(np.asarray(diffuse, dtype=np.float32))[0]
                    mat_alpha = int(uniform_rgba[3])

            img = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
            if img is not None and getattr(vis, "uv", None) is not None and len(vis.uv) == len(mesh.vertices):
                arr = np.asarray(img)
                if arr.ndim == 2:
                    arr = np.stack([arr, arr, arr], axis=-1)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    if arr.shape[2] == 3:
                        alpha_ch = np.full(arr.shape[:2] + (1,), mat_alpha, dtype=np.uint8)
                        tex_arr = np.concatenate([arr, alpha_ch], axis=-1)
                    else:
                        tex_arr = arr[:, :, :4].astype(np.uint8)
                    uvs = np.asarray(vis.uv, dtype=np.float32)
                    if np.any(tex_arr[:, :, 3] < 252):
                        is_transparent = True

        # Per-face or per-vertex explicit colors (override when present and texture absent)
        if tex_arr is None:
            if hasattr(vis, "face_colors") and vis.face_colors is not None and len(vis.face_colors) == num_faces:
                fc = _normalize_rgba_array(vis.face_colors)
                if np.all(fc == fc[0]):
                    uniform_rgba = fc[0]
                else:
                    face_rgba = fc
                if np.any(fc[:, 3] < 252):
                    is_transparent = True
            elif kind == "vertex" and hasattr(vis, "vertex_colors") and vis.vertex_colors is not None and len(vis.vertex_colors) == len(mesh.vertices):
                vc = _normalize_rgba_array(vis.vertex_colors).astype(np.float32)
                fc = np.round(np.mean(vc[mesh.faces], axis=1)).astype(np.uint8)
                if np.all(fc == fc[0]):
                    uniform_rgba = fc[0]
                else:
                    face_rgba = fc
                if np.any(fc[:, 3] < 252):
                    is_transparent = True
            elif hasattr(vis, "main_color") and vis.main_color is not None:
                mc = _normalize_rgba_array(np.asarray(vis.main_color))[0]
                uniform_rgba = mc
                if mc[3] < 252:
                    is_transparent = True

        if int(uniform_rgba[3]) < 252:
            is_transparent = True
    except Exception:
        pass

    return {
        "face_rgba": face_rgba,
        "uniform_rgba": uniform_rgba,
        "tex_arr": tex_arr,
        "uvs": uvs,
        "faces": np.asarray(mesh.faces, dtype=np.int64),
        "is_transparent": is_transparent,
    }


def _sample_appearance(
    appearances: list,
    geom_ids: np.ndarray,
    prim_ids: np.ndarray,
    prim_uvs: np.ndarray,
    bilinear: bool = True,
) -> np.ndarray:
    """
    Samples exact (M, 4) float32 RGBA [0..255] colors for hit rays using
    per-geometry texture coordinates (bilinear filtered, modulated by baseColorFactor),
    per-face colors, or uniform colors.
    """
    n = len(geom_ids)
    out = np.empty((n, 4), dtype=np.float32)
    for gid in np.unique(geom_ids):
        mask = geom_ids == gid
        app = appearances[int(gid)]
        if app["tex_arr"] is not None and app["uvs"] is not None:
            tex = app["tex_arr"]
            th, tw = tex.shape[0], tex.shape[1]
            pids = prim_ids[mask]
            tri_uvs = app["uvs"][app["faces"][pids]]  # (K, 3, 2)
            buv = prim_uvs[mask]  # (K, 2) -> b1, b2
            w0 = (1.0 - buv[:, 0] - buv[:, 1])[:, None]
            w1 = buv[:, 0:1]
            w2 = buv[:, 1:2]
            uv_hit = w0 * tri_uvs[:, 0, :] + w1 * tri_uvs[:, 1, :] + w2 * tri_uvs[:, 2, :]
            u_mod = np.mod(uv_hit[:, 0], 1.0)
            v_mod = 1.0 - np.mod(uv_hit[:, 1], 1.0)
            if bilinear and tw > 1 and th > 1:
                fx = u_mod * (tw - 1)
                fy = v_mod * (th - 1)
                x0 = np.floor(fx).astype(np.int32)
                y0 = np.floor(fy).astype(np.int32)
                x1 = (x0 + 1) % tw
                y1 = (y0 + 1) % th
                dx = (fx - x0)[:, None]
                dy = (fy - y0)[:, None]
                c00 = tex[y0, x0, :4].astype(np.float32)
                c10 = tex[y0, x1, :4].astype(np.float32)
                c01 = tex[y1, x0, :4].astype(np.float32)
                c11 = tex[y1, x1, :4].astype(np.float32)
                sampled = (
                    c00 * ((1.0 - dx) * (1.0 - dy))
                    + c10 * (dx * (1.0 - dy))
                    + c01 * ((1.0 - dx) * dy)
                    + c11 * (dx * dy)
                )
            else:
                px = np.clip(u_mod * (tw - 1), 0, tw - 1).astype(np.int32)
                py = np.clip(v_mod * (th - 1), 0, th - 1).astype(np.int32)
                sampled = tex[py, px, :4].astype(np.float32)
            # Modulate texture by material baseColorFactor per glTF 2.0 PBR spec
            factor = app["uniform_rgba"].astype(np.float32) / 255.0
            sampled[:, :3] *= factor[:3]
            out[mask] = sampled
        elif app["face_rgba"] is not None:
            pids = np.clip(prim_ids[mask], 0, len(app["face_rgba"]) - 1)
            out[mask] = app["face_rgba"][pids].astype(np.float32)
        else:
            out[mask] = app["uniform_rgba"].astype(np.float32)
    return out


def extract_scene_geometries(loaded) -> list:
    """
    Converts an already-loaded trimesh.Scene or trimesh.Trimesh directly into a list of
    world-space trimesh.Trimesh instances (zero disk GLB export/reload round-trip!).
    """
    if isinstance(loaded, trimesh.Trimesh):
        return [loaded] if len(loaded.faces) > 0 else []

    geometries = []
    try:
        dumped = loaded.dump(concatenate=False)
        for g in dumped:
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0 and len(g.vertices) > 0:
                geometries.append(g)
    except Exception:
        for name, geom in loaded.geometry.items():
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                transform = loaded.graph.get(name)[0] if name in loaded.graph.nodes_geometry else np.eye(4)
                g_copy = geom.copy()
                g_copy.apply_transform(transform)
                geometries.append(g_copy)
    return geometries


def extract_world_geometries(model_path: str) -> list:
    """
    Loads .glb/.gltf/.obj/.ply/.stl and returns a list of trimesh.Trimesh
    instances transformed accurately into world coordinates via Scene.dump().
    """
    loaded = trimesh.load(model_path, force="scene")
    return extract_scene_geometries(loaded)


def prepare_raycast_scene(geometries: list, edge_max_faces: int = 1200) -> dict:
    """
    Builds the Open3D Embree RaycastingScene BVH and appearance tables ONCE so multi-view
    renders can reuse the same BVH across all camera perspectives without rebuilding it.
    """
    if not geometries:
        raise ValueError("No valid triangle meshes provided.")

    opaque_scene = o3d.t.geometry.RaycastingScene()
    opaque_apps = []
    opaque_skip_edge_gids = set()
    trans_scene = o3d.t.geometry.RaycastingScene()
    trans_apps = []
    all_vertices = []

    for g in geometries:
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0 or len(g.vertices) == 0:
            continue
        all_vertices.append(g.vertices)
        app = _extract_geometry_appearance(g)
        v_tensor = o3d.core.Tensor(np.ascontiguousarray(g.vertices, dtype=np.float32))
        f_tensor = o3d.core.Tensor(np.ascontiguousarray(g.faces, dtype=np.int64))
        o3d_mesh = o3d.t.geometry.TriangleMesh(v_tensor, f_tensor)
        if app["is_transparent"]:
            trans_scene.add_triangles(o3d_mesh)
            trans_apps.append(app)
        else:
            gid = len(opaque_apps)
            opaque_scene.add_triangles(o3d_mesh)
            opaque_apps.append(app)
            if edge_max_faces and len(g.faces) > edge_max_faces:
                opaque_skip_edge_gids.add(gid)

    if not all_vertices:
        raise ValueError("No valid vertices found in provided geometries.")

    stacked_v = np.vstack(all_vertices)
    bbox_min = np.min(stacked_v, axis=0)
    bbox_max = np.max(stacked_v, axis=0)
    return {
        "opaque_scene": opaque_scene,
        "opaque_apps": opaque_apps,
        "opaque_skip_edge_gids": opaque_skip_edge_gids,
        "trans_scene": trans_scene,
        "trans_apps": trans_apps,
        "bbox_center": (bbox_min + bbox_max) / 2.0,
        "bbox_size": max(float(np.max(bbox_max - bbox_min)), 1e-4),
    }


def _compute_shading(normals: np.ndarray, double_sided: bool = True) -> np.ndarray:
    """Dual-light hemisphere shading; double_sided handles mixed CAD winding cleanly."""
    key_light = np.array([0.45, 0.80, 0.55], dtype=np.float32)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([-0.55, 0.35, -0.45], dtype=np.float32)
    fill_light /= np.linalg.norm(fill_light)

    raw_key = np.sum(normals * key_light, axis=-1)
    raw_fill = np.sum(normals * fill_light, axis=-1)
    dot_key = np.abs(raw_key) if double_sided else np.maximum(0.0, raw_key)
    dot_fill = np.abs(raw_fill) if double_sided else np.maximum(0.0, raw_fill)
    hemi = 0.5 + 0.5 * (np.abs(normals[..., 1]) if double_sided else normals[..., 1])
    ambient = 0.24 + 0.12 * hemi
    return np.clip(ambient + 0.62 * dot_key + 0.22 * dot_fill, 0.0, 1.2)


def _orient_normals_to_view(normals: np.ndarray, ray_dirs: np.ndarray) -> np.ndarray:
    """Flip face normals toward incoming camera rays so mixed CAD winding shades physically."""
    dot_nv = np.sum(normals * ray_dirs, axis=-1, keepdims=True)
    return np.where(dot_nv > 0.0, -normals, normals)


def _trace_soft_sun_shadows(
    scene: "o3d.t.geometry.RaycastingScene",
    hit_pts: np.ndarray,
    eff_normals: np.ndarray,
    sun_dir: np.ndarray,
    shadow_samples: int = 4,
    sun_angular_radius: float = 0.035,
    bias: float = 0.18,
) -> np.ndarray:
    """
    Cast multi-sample soft-penumbra shadow rays toward the sun using Open3D Embree BVH.
    Returns visibility factor in [0.0 (full shadow) .. 1.0 (full sun)] for each hit point.
    """
    m = len(hit_pts)
    if m == 0:
        return np.ones(0, dtype=np.float32)

    s = sun_dir.astype(np.float32)
    s /= np.linalg.norm(s) + 1e-8
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(s[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    t1 = np.cross(up, s)
    t1 /= np.linalg.norm(t1) + 1e-8
    t2 = np.cross(s, t1)

    # Only trace rays on surfaces facing the sun; back-facing surfaces are naturally self-shadowed
    n_dot_s = np.sum(eff_normals * s[None, :], axis=-1)
    lit_candidates = n_dot_s > 0.02
    vis = np.zeros(m, dtype=np.float32)
    cand_idx = np.flatnonzero(lit_candidates)
    if len(cand_idx) == 0:
        return vis

    orig = hit_pts[cand_idx] + eff_normals[cand_idx] * bias
    n_samp = max(1, int(shadow_samples))
    rng = np.random.default_rng(42)
    acc = np.zeros(len(cand_idx), dtype=np.float32)

    # Golden-angle disk offsets for smooth penumbras without banding
    golden = 2.39996323
    for k in range(n_samp):
        if n_samp == 1:
            d_k = np.broadcast_to(s, orig.shape).copy()
        else:
            r = sun_angular_radius * np.sqrt((k + 0.5) / n_samp)
            theta = k * golden + rng.uniform(0.0, 2.0 * np.pi, size=len(cand_idx)).astype(np.float32)
            dx = (r * np.cos(theta))[:, None]
            dy = (r * np.sin(theta))[:, None]
            d_k = s[None, :] + dx * t1[None, :] + dy * t2[None, :]
            d_k /= np.linalg.norm(d_k, axis=-1, keepdims=True) + 1e-8
        rays_s = np.concatenate([orig, d_k], axis=-1).astype(np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays_s)))
        th = ans["t_hit"].numpy()
        acc += (~np.isfinite(th)).astype(np.float32)

    vis[cand_idx] = acc / float(n_samp)
    return vis


def _trace_ambient_occlusion(
    scene: "o3d.t.geometry.RaycastingScene",
    hit_pts: np.ndarray,
    eff_normals: np.ndarray,
    ao_samples: int = 8,
    ao_radius: float = 14.0,
    bias: float = 0.14,
) -> np.ndarray:
    """
    Cast short cosine-weighted hemisphere rays to compute crisp contact shadows & crevice AO
    at wood-to-wood joinery seams, under eaves, and where posts meet ground/mulch.
    Returns occlusion visibility in [0.0 .. 1.0].
    """
    m = len(hit_pts)
    n_samp = max(0, int(ao_samples))
    if m == 0 or n_samp == 0:
        return np.ones(m, dtype=np.float32)

    # Build orthonormal tangent frame per hit normal
    ref = np.where(np.abs(eff_normals[:, 1:2]) < 0.85, np.array([0.0, 1.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    t1 = np.cross(ref, eff_normals)
    t1 /= np.linalg.norm(t1, axis=-1, keepdims=True) + 1e-8
    t2 = np.cross(eff_normals, t1)

    orig = hit_pts + eff_normals * bias
    rng = np.random.default_rng(1337)
    phi_jitter = rng.uniform(0.0, 2.0 * np.pi, size=m).astype(np.float32)
    golden = 2.39996323
    occl = np.zeros(m, dtype=np.float32)

    for k in range(n_samp):
        # Cosine-weighted hemisphere stratified sampling (already unit-length: r^2 + z^2 == 1!)
        u1 = (k + rng.uniform(0.15, 0.85, size=m).astype(np.float32)) / float(n_samp)
        r = np.sqrt(np.clip(u1, 0.0, 0.96))
        z = np.sqrt(np.clip(1.0 - r * r, 0.04, 1.0))
        phi = phi_jitter + k * golden
        lx = (r * np.cos(phi))[:, None]
        ly = (r * np.sin(phi))[:, None]
        lz = z[:, None]
        dirs_ao = lx * t1 + ly * t2 + lz * eff_normals
        rays_ao = np.empty((m, 6), dtype=np.float32)
        rays_ao[:, :3] = orig
        rays_ao[:, 3:6] = dirs_ao
        ans = scene.cast_rays(o3d.core.Tensor(rays_ao))
        th = ans["t_hit"].numpy()
        # Smooth distance falloff so close crevices darken more than distant surfaces
        hit_close = np.isfinite(th) & (th < ao_radius)
        weight = np.where(hit_close, 1.0 - np.clip(th / ao_radius, 0.0, 1.0), 0.0)
        occl += weight.astype(np.float32)

    return np.clip(1.0 - (occl / float(n_samp)), 0.0, 1.0)


def _compute_realistic_lighting(
    eff_normals: np.ndarray,
    ray_dirs: np.ndarray,
    sun_dir: np.ndarray,
    sun_vis: np.ndarray,
    ao_vis: np.ndarray,
    ao_strength: float = 0.55,
    sun_intensity: float = 0.92,
    sky_intensity: float = 0.44,
    spec_strength: float = 0.08,
) -> tuple:
    """
    Computes physically grounded outdoor RGB illumination (direct warm sun + cool sky hemisphere
    + warm ground bounce + soft contact AO + subtle satin Blinn-Phong specular).
    Returns (diffuse_rgb_multiplier (M, 3), specular_rgb_add (M, 3)).
    """
    s = sun_dir.astype(np.float32)
    s /= np.linalg.norm(s) + 1e-8
    v = -ray_dirs  # toward camera

    n_dot_s = np.maximum(0.0, np.sum(eff_normals * s[None, :], axis=-1))
    # Subtle side-fill so shaded vertical faces still show crisp planar separation
    fill_dir = np.array([-s[0] * 0.85, 0.38, s[2] * 0.55 + 0.35], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir) + 1e-8
    n_dot_f = np.maximum(0.0, np.sum(eff_normals * fill_dir[None, :], axis=-1))

    # AO multiplier
    ao_mod = (1.0 - ao_strength) + ao_strength * ao_vis

    # Sky hemisphere & warm ground bounce colors
    hemi_up = np.clip(0.5 + 0.5 * eff_normals[:, 1], 0.0, 1.0)[:, None]
    sky_col = np.array([0.86, 0.92, 1.03], dtype=np.float32)[None, :]
    ground_col = np.array([0.82, 0.75, 0.68], dtype=np.float32)[None, :]
    ambient_rgb = (sky_col * hemi_up + ground_col * (1.0 - hemi_up)) * sky_intensity * ao_mod[:, None]

    # Cool sky directional bounce on shaded sides
    fill_col = np.array([0.88, 0.93, 1.00], dtype=np.float32)[None, :]
    fill_rgb = fill_col * (0.14 * n_dot_f * ao_mod)[:, None]

    # Warm daylight direct key
    sun_col = np.array([1.06, 0.99, 0.90], dtype=np.float32)[None, :]
    direct_rgb = sun_col * (sun_intensity * n_dot_s * sun_vis)[:, None]

    diff_rgb = np.clip(ambient_rgb + fill_rgb + direct_rgb, 0.0, 1.38)

    # Subtle satin wood Blinn-Phong specular highlight on sunlit faces
    half_v = s[None, :] + v
    half_v /= np.linalg.norm(half_v, axis=-1, keepdims=True) + 1e-8
    n_dot_h = np.maximum(0.0, np.sum(eff_normals * half_v, axis=-1))
    spec = (spec_strength * (n_dot_h ** 18.0) * sun_vis * (n_dot_s > 0.01))[:, None] * sun_col * 255.0

    return diff_rgb, spec


def _compute_edge_mask(
    hits: np.ndarray,
    normals: np.ndarray,
    hit_mask: np.ndarray,
    scale: float,
    gids: np.ndarray = None,
    seam_lines: bool = False,
    skip_gids: set = None,
) -> tuple:
    """
    Detects crisp architectural silhouette/crease edges and (optionally) coplanar wood-to-wood
    member joinery seams from depth, normal, and geometry-ID buffers.
    Returns (crease_mask, seam_mask) booleans of shape (H, W).
    """
    crease = np.zeros(hits.shape, dtype=bool)
    seam = np.zeros(hits.shape, dtype=bool)
    depth_thresh = max(1.5, 0.012 * scale)
    safe_hits = np.where(hit_mask, hits, 0.0)

    if skip_gids and gids is not None:
        valid_edge_px = hit_mask & (~np.isin(gids, list(skip_gids)))
    else:
        valid_edge_px = hit_mask

    for dy, dx in ((0, 1), (1, 0)):
        h0 = safe_hits[:-1, :-1]
        h1 = safe_hits[dy:hits.shape[0] - 1 + dy, dx:hits.shape[1] - 1 + dx]
        m0 = hit_mask[:-1, :-1]
        m1 = hit_mask[dy:hits.shape[0] - 1 + dy, dx:hits.shape[1] - 1 + dx]
        v0 = valid_edge_px[:-1, :-1]
        v1 = valid_edge_px[dy:hits.shape[0] - 1 + dy, dx:hits.shape[1] - 1 + dx]
        both_v = v0 & v1
        silhouette = (m0 ^ m1) & (v0 | v1)
        depth_jump = both_v & (np.abs(h0 - h1) > depth_thresh)
        n0 = normals[:-1, :-1]
        n1 = normals[dy:normals.shape[0] - 1 + dy, dx:normals.shape[1] - 1 + dx]
        # Ignore sign flips caused by mixed winding on coplanar CAD triangles
        normal_crease = both_v & (np.abs(np.sum(n0 * n1, axis=-1)) < 0.78)
        crease[:-1, :-1] |= silhouette | depth_jump | normal_crease

        if seam_lines and gids is not None:
            g0 = gids[:-1, :-1]
            g1 = gids[dy:gids.shape[0] - 1 + dy, dx:gids.shape[1] - 1 + dx]
            gid_seam = both_v & (g0 != g1) & (np.abs(h0 - h1) < 12.0)
            seam[:-1, :-1] |= gid_seam

    return crease, seam


def _build_camera_rays(
    W: int,
    H: int,
    bbox_center: np.ndarray,
    bbox_size: float,
    camera_pos=None,
    camera_target=None,
    fov_deg: float = 55.0,
    camera_up=None,
    rvec=None,
    tvec=None,
    cam_matrix_k=None,
    ssaa: int = 1,
):
    """Constructs supersampled camera rays and returns a 3D->2D projection callable."""
    import cv2

    Ws, Hs = int(W * ssaa), int(H * ssaa)
    if cam_matrix_k is not None and rvec is not None and tvec is not None:
        rvec_arr = np.array(rvec, dtype=np.float64)
        tvec_arr = np.array(tvec, dtype=np.float64)
        K_arr = np.array(cam_matrix_k, dtype=np.float64)
        R_w2c, _ = cv2.Rodrigues(rvec_arr)
        R_c2w = R_w2c.T
        pos = (-R_c2w @ tvec_arr.flatten()).astype(np.float32)

        fx, fy = K_arr[0, 0] * ssaa, K_arr[1, 1] * ssaa
        cx, cy = K_arr[0, 2] * ssaa, K_arr[1, 2] * ssaa
        u_coords = np.arange(Ws, dtype=np.float32) + 0.5
        v_coords = np.arange(Hs, dtype=np.float32) + 0.5
        u_grid, v_grid = np.meshgrid(u_coords, v_coords)

        dirs_c = np.stack([(u_grid - cx) / fx, (v_grid - cy) / fy, np.ones_like(u_grid)], axis=-1)
        dirs = dirs_c @ R_c2w.T
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

        def project_3d(pt):
            p_c = R_w2c @ (np.asarray(pt, dtype=np.float64) - pos.astype(np.float64))
            if p_c[2] <= 1e-4:
                return None
            return (float(K_arr[0, 0] * p_c[0] / p_c[2] + K_arr[0, 2]), float(K_arr[1, 1] * p_c[1] / p_c[2] + K_arr[1, 2]))

        return pos, dirs, Ws, Hs, project_3d

    target = bbox_center.astype(np.float32) if camera_target is None else np.array(camera_target, dtype=np.float32)
    if camera_pos is None:
        dist = bbox_size * 1.35
        pos = target + np.array([dist * 0.7, dist * 0.8, dist * 0.7], dtype=np.float32)
    else:
        pos = np.array(camera_pos, dtype=np.float32)

    if camera_up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        up = np.array(camera_up, dtype=np.float32)
        up /= np.linalg.norm(up) + 1e-6

    forward = target - pos
    dist_to_target = np.linalg.norm(forward)
    forward = np.array([0.0, 0.0, -1.0], dtype=np.float32) if dist_to_target < 1e-6 else (forward / dist_to_target)

    right = np.cross(forward, up)
    norm_r = np.linalg.norm(right)
    if norm_r < 1e-6:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(forward, up)
        norm_r = np.linalg.norm(right)
    right /= norm_r
    true_up = np.cross(right, forward)

    tan_half_fov = float(np.tan(np.radians(fov_deg) / 2.0))
    aspect = W / float(H)
    xs = (np.linspace(-1.0, 1.0, Ws) * tan_half_fov * aspect).astype(np.float32)
    ys = (-np.linspace(-1.0, 1.0, Hs) * tan_half_fov).astype(np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    dirs = grid_x[..., None] * right + grid_y[..., None] * true_up + forward
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    def project_3d(pt):
        d = np.asarray(pt, dtype=np.float64) - pos.astype(np.float64)
        z = float(np.dot(d, forward))
        if z <= 1e-4:
            return None
        ndc_x = float(np.dot(d, right)) / (z * tan_half_fov * aspect)
        ndc_y = float(np.dot(d, true_up)) / (z * tan_half_fov)
        px = (ndc_x + 1.0) * 0.5 * (W - 1)
        py = (1.0 - ndc_y) * 0.5 * (H - 1)
        return (px, py)

    return pos, dirs, Ws, Hs, project_3d


def _draw_annotations_and_hud(img: Image.Image, project_3d, annotations: dict):
    """Draws 3D world-space lines/badges and 2D title/legend cards onto rendered PIL image."""
    if not annotations:
        return img

    img = img.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_label = _load_font(14, bold=True)
    font_title = _load_font(18, bold=True)
    font_sub = _load_font(13, bold=True)
    font_body = _load_font(12, bold=False)
    font_bold = _load_font(12, bold=True)

    # 1. 3D projected lines (solid or dashed) + optional midpoint badge
    for item in annotations.get("lines", []):
        p0_2d = project_3d(item["p0"])
        p1_2d = project_3d(item["p1"])
        if p0_2d is None or p1_2d is None:
            continue
        col = tuple(item.get("color", [220, 38, 38, 255]))
        if len(col) == 3:
            col = col + (255,)
        width = int(item.get("width", 3))
        if item.get("dashed", False):
            x0, y0 = p0_2d
            x1, y1 = p1_2d
            length = float(np.hypot(x1 - x0, y1 - y0))
            steps = max(1, int(length // 12))
            for s in range(0, steps, 2):
                t0 = s / float(steps)
                t1 = min(1.0, (s + 1) / float(steps))
                draw.line(
                    [(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0), (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)],
                    fill=col,
                    width=width,
                )
        else:
            draw.line([p0_2d, p1_2d], fill=col, width=width)
        for pt in (p0_2d, p1_2d):
            draw.ellipse([pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4], fill=col)
        if item.get("label"):
            off = item.get("label_offset", [0, -14])
            mx = (p0_2d[0] + p1_2d[0]) * 0.5 + off[0]
            my = (p0_2d[1] + p1_2d[1]) * 0.5 + off[1]
            txt = item["label"]
            tb = draw.textbbox((0, 0), txt, font=font_bold)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            draw.rounded_rectangle([mx - tw / 2 - 7, my - th / 2 - 4, mx + tw / 2 + 7, my + th / 2 + 4], radius=5, fill=(255, 255, 255, 240), outline=col, width=2)
            draw.text((mx - tw / 2, my - th / 2 - 1), txt, font=font_bold, fill=(15, 23, 42, 255))

    # 2. 3D projected pill callouts (optional 2D offset target + subtitle)
    for lbl in annotations.get("labels", []):
        pt = project_3d(lbl["pos"])
        if pt is None:
            continue
        text = lbl["text"]
        sub = lbl.get("subtitle")
        bg = tuple(lbl.get("bg", [255, 255, 255, 242]))
        fg = tuple(lbl.get("fg", [15, 23, 42, 255]))
        border = tuple(lbl.get("border", [51, 65, 85, 255]))
        anchor = tuple(lbl["text_pos"]) if lbl.get("text_pos") else pt
        if lbl.get("text_pos"):
            draw.line([pt, anchor], fill=border, width=2)
            draw.ellipse([pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4], fill=border)
        b1 = draw.textbbox((0, 0), text, font=font_label)
        w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
        if sub:
            b2 = draw.textbbox((0, 0), sub, font=font_body)
            w2, h2 = b2[2] - b2[0], b2[3] - b2[1]
            bw, bh = max(w1, w2) + 18, h1 + h2 + 16
        else:
            bw, bh = w1 + 18, h1 + 10
        rx0, ry0 = anchor[0] - bw / 2, anchor[1] - bh / 2
        draw.rounded_rectangle([rx0, ry0, rx0 + bw, ry0 + bh], radius=6, fill=bg, outline=border, width=2)
        draw.text((anchor[0] - w1 / 2, ry0 + 5), text, font=font_label, fill=fg)
        if sub:
            draw.text((anchor[0] - w2 / 2, ry0 + 9 + h1), sub, font=font_body, fill=(71, 85, 105, 255))

    # 3. 2D Title Card (top-left)
    tc = annotations.get("title_card")
    if tc:
        bullets = tc.get("bullets", [])
        card_w = int(tc.get("width", 520))
        card_h = 68 + len(bullets) * 20 + 10
        x0, y0 = 24, 24
        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=10, fill=(15, 23, 42, 232), outline=(148, 163, 184, 110), width=1)
        draw.text((x0 + 18, y0 + 14), tc.get("title", ""), font=font_title, fill=(255, 255, 255, 255))
        draw.text((x0 + 18, y0 + 38), tc.get("subtitle", ""), font=font_sub, fill=(56, 189, 248, 255))
        for idx, line_txt in enumerate(bullets):
            draw.text((x0 + 18, y0 + 64 + idx * 20), line_txt, font=font_body, fill=(226, 232, 240, 255))

    # 4. 2D Legend Card (top-right)
    leg = annotations.get("legend")
    if leg:
        items = leg.get("items", [])
        W = img.size[0]
        card_w = int(leg.get("width", 355))
        card_h = 46 + len(items) * 24 + 8
        x0, y0 = W - card_w - 24, 24
        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=10, fill=(255, 255, 255, 238), outline=(203, 213, 225, 255), width=1)
        draw.text((x0 + 16, y0 + 12), leg.get("title", "LEGEND"), font=font_bold, fill=(51, 65, 85, 255))
        draw.line([(x0 + 16, y0 + 32), (x0 + card_w - 16, y0 + 32)], fill=(226, 232, 240, 255), width=1)
        for idx, entry in enumerate(items):
            yy = y0 + 42 + idx * 24
            sw_col = tuple(entry["color"])
            if len(sw_col) == 3:
                sw_col = sw_col + (255,)
            draw.rounded_rectangle([x0 + 16, yy, x0 + 32, yy + 16], radius=3, fill=sw_col, outline=(71, 85, 105, 180), width=1)
            draw.text((x0 + 42, yy + 1), entry["label"], font=font_body, fill=(30, 41, 59, 255))

    composited = Image.alpha_composite(img, overlay)
    return composited.convert("RGB")


def render_geometries_to_image(
    geometries: list,
    output_png_path: str,
    resolution=512,
    camera_pos: list = None,
    camera_target: list = None,
    fov_deg: float = 55.0,
    camera_up: list = None,
    rvec=None,
    tvec=None,
    cam_matrix_k=None,
    double_sided: bool = True,
    ssaa: int = 1,
    edge_lines: bool = True,
    max_transparent_layers: int = 6,
    bg_top=(230, 238, 248),
    bg_bottom=(245, 247, 250),
    annotations: dict = None,
    cast_shadows: bool = False,
    shadow_samples: int = 4,
    sun_dir: list = None,
    sun_angular_radius: float = 0.035,
    ao_samples: int = 0,
    ao_radius: float = 14.0,
    ao_strength: float = 0.55,
    sun_intensity: float = 0.92,
    sky_intensity: float = 0.44,
    spec_strength: float = 0.08,
    seam_lines: bool = False,
    crease_darken: float = 0.78,
    seam_darken: float = 0.60,
    edge_max_faces: int = 1200,
    prebuilt_scene: dict = None,
    ao_stride: int = None,
    jpeg_quality: int = 88,
) -> str:
    """
    Renders a list of world-space trimesh.Trimesh geometries cleanly via Open3D CPU raycasting
    with multi-layer front-to-back transparency peeling, optional ray-traced soft sun shadows &
    contact ambient occlusion, crease/joinery-seam edges, bilinear textures, optional SSAA,
    and 3D-to-2D CAD annotations. Pass `prebuilt_scene` from `prepare_raycast_scene()` to reuse
    the Embree BVH across multiple views!
    """
    if isinstance(resolution, (tuple, list)):
        W, H = int(resolution[0]), int(resolution[1])
    else:
        W = H = int(resolution)

    ps = prebuilt_scene if prebuilt_scene is not None else prepare_raycast_scene(geometries, edge_max_faces=edge_max_faces)
    opaque_scene = ps["opaque_scene"]
    opaque_apps = ps["opaque_apps"]
    opaque_skip_edge_gids = ps["opaque_skip_edge_gids"]
    trans_scene = ps["trans_scene"]
    trans_apps = ps["trans_apps"]
    bbox_center = ps["bbox_center"]
    bbox_size = ps["bbox_size"]

    pos, dirs, Ws, Hs, project_3d = _build_camera_rays(
        W, H, bbox_center, bbox_size,
        camera_pos=camera_pos, camera_target=camera_target, fov_deg=fov_deg,
        camera_up=camera_up, rvec=rvec, tvec=tvec, cam_matrix_k=cam_matrix_k, ssaa=ssaa,
    )

    origins = np.broadcast_to(pos, dirs.shape)
    rays = np.concatenate([origins, dirs], axis=-1).reshape(-1, 6)
    flat_dirs = dirs.reshape(-1, 3)

    # Background studio / sky gradient
    grad_t = np.linspace(0.0, 1.0, Hs, dtype=np.float32)[:, None]
    bg = np.zeros((Hs, Ws, 3), dtype=np.float32)
    for c in range(3):
        bg[..., c] = bg_top[c] * (1.0 - grad_t) + bg_bottom[c] * grad_t

    use_realistic = bool(cast_shadows or ao_samples > 0)
    sun_vec = np.array(sun_dir if sun_dir is not None else [0.52, 0.72, 0.46], dtype=np.float32)
    sun_vec /= np.linalg.norm(sun_vec) + 1e-8

    # 1. Opaque ray pass
    t_opaque = np.full(Ws * Hs, np.inf, dtype=np.float32)
    base_canvas = bg.reshape(-1, 3).copy()
    if opaque_apps:
        ans = opaque_scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays, dtype=np.float32)))
        hits = ans["t_hit"].numpy()
        normals = ans["primitive_normals"].numpy()
        gids = ans["geometry_ids"].numpy()
        pids = ans["primitive_ids"].numpy()
        buvs = ans["primitive_uvs"].numpy()

        hit_mask = np.isfinite(hits)
        if np.any(hit_mask):
            t_opaque[hit_mask] = hits[hit_mask]
            rgba = _sample_appearance(opaque_apps, gids[hit_mask], pids[hit_mask], buvs[hit_mask], bilinear=True)
            hit_normals = normals[hit_mask]
            hit_dirs = flat_dirs[hit_mask]

            if use_realistic:
                eff_n = _orient_normals_to_view(hit_normals, hit_dirs) if double_sided else hit_normals
                hit_pts = rays[hit_mask, :3] + hit_dirs * hits[hit_mask, None]
                sun_vis = (
                    _trace_soft_sun_shadows(
                        opaque_scene, hit_pts, eff_n, sun_vec,
                        shadow_samples=shadow_samples,
                        sun_angular_radius=sun_angular_radius,
                    )
                    if cast_shadows
                    else np.ones(len(hit_pts), dtype=np.float32)
                )
                if ao_samples > 0:
                    # AO is a smooth low-frequency illumination field: trace on a strided sub-grid
                    # (default stride=2 when ssaa>=2 -> 4x-9x faster with smoother contact shadows!)
                    eff_stride = ao_stride if ao_stride is not None else (max(2, ssaa) if (Ws * Hs >= 1_200_000) else 1)
                    if eff_stride > 1:
                        import cv2
                        hm_2d = hit_mask.reshape(Hs, Ws)
                        sub_hm = hm_2d[::eff_stride, ::eff_stride]
                        sub_h, sub_w = sub_hm.shape
                        # Build full-res hit_pts & eff_n grids only for strided hits
                        sub_idx_y, sub_idx_x = np.nonzero(sub_hm)
                        flat_sub_idx = (sub_idx_y * eff_stride) * Ws + (sub_idx_x * eff_stride)
                        sub_dirs = flat_dirs[flat_sub_idx]
                        sub_pts = rays[flat_sub_idx, :3] + sub_dirs * hits[flat_sub_idx, None]
                        sub_nrm = normals[flat_sub_idx]
                        sub_eff_n = _orient_normals_to_view(sub_nrm, sub_dirs) if double_sided else sub_nrm
                        sub_ao_vals = _trace_ambient_occlusion(
                            opaque_scene, sub_pts, sub_eff_n,
                            ao_samples=ao_samples,
                            ao_radius=ao_radius,
                        )
                        ao_grid = np.ones((sub_h, sub_w), dtype=np.float32)
                        ao_grid[sub_idx_y, sub_idx_x] = sub_ao_vals
                        ao_grid = cv2.GaussianBlur(ao_grid, (3, 3), 0.7)
                        ao_full = cv2.resize(ao_grid, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
                        ao_vis = ao_full.reshape(-1)[hit_mask]
                    else:
                        ao_vis = _trace_ambient_occlusion(
                            opaque_scene, hit_pts, eff_n,
                            ao_samples=ao_samples,
                            ao_radius=ao_radius,
                        )
                else:
                    ao_vis = np.ones(len(hit_pts), dtype=np.float32)
                diff_rgb, spec_rgb = _compute_realistic_lighting(
                    eff_n, hit_dirs, sun_vec, sun_vis, ao_vis,
                    ao_strength=ao_strength,
                    sun_intensity=sun_intensity,
                    sky_intensity=sky_intensity,
                    spec_strength=spec_strength,
                )
                raw_rgb = rgba[:, :3] * diff_rgb + spec_rgb
                # Gentle photographic highlight roll-off above 210/255 so bright sunlit concrete
                # retains surface grain instead of hard-clipping to pure white
                over = np.maximum(0.0, raw_rgb - 210.0)
                shaded = np.where(raw_rgb > 210.0, 210.0 + 45.0 * (over / (over + 45.0)), raw_rgb)
                shaded = np.clip(shaded, 0.0, 255.0)
            else:
                intensity = _compute_shading(hit_normals, double_sided=double_sided)[:, None]
                shaded = np.clip(rgba[:, :3] * intensity, 0.0, 255.0)

            if edge_lines or seam_lines:
                crease_2d, seam_2d = _compute_edge_mask(
                    hits.reshape(Hs, Ws),
                    normals.reshape(Hs, Ws, 3),
                    hit_mask.reshape(Hs, Ws),
                    bbox_size,
                    gids=gids.reshape(Hs, Ws),
                    seam_lines=seam_lines,
                    skip_gids=opaque_skip_edge_gids if use_realistic else None,
                )
                if edge_lines:
                    c_on_hit = crease_2d.reshape(-1)[hit_mask]
                    c_mult = crease_darken if use_realistic else 0.65
                    shaded[c_on_hit] *= c_mult
                if seam_lines:
                    s_on_hit = seam_2d.reshape(-1)[hit_mask]
                    shaded[s_on_hit] *= seam_darken

            base_canvas[hit_mask] = shaded

    # 2. Front-to-back alpha-compositing ray-peeling pass for translucent meshes
    if trans_apps:
        accum_rgb = np.zeros((Ws * Hs, 3), dtype=np.float32)
        accum_a = np.zeros(Ws * Hs, dtype=np.float32)
        active = np.ones(Ws * Hs, dtype=bool)
        cur_rays = rays.copy()

        for _ in range(max_transparent_layers):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                break
            ans_t = trans_scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(cur_rays[idx], dtype=np.float32)))
            th = ans_t["t_hit"].numpy()
            valid = np.isfinite(th)
            # Only composite transparent hits strictly in front of the opaque surface
            prior_travel = np.linalg.norm(cur_rays[idx, :3] - origins.reshape(-1, 3)[idx], axis=1)
            in_front = valid & ((prior_travel + th) < (t_opaque[idx] - 1e-3))

            missed_idx = idx[~in_front]
            active[missed_idx] = False
            hit_idx = idx[in_front]
            if len(hit_idx) == 0:
                break

            local_sel = in_front
            gn = ans_t["primitive_normals"].numpy()[local_sel]
            gg = ans_t["geometry_ids"].numpy()[local_sel]
            gp = ans_t["primitive_ids"].numpy()[local_sel]
            gu = ans_t["primitive_uvs"].numpy()[local_sel]

            rgba = _sample_appearance(trans_apps, gg, gp, gu)
            src_a = rgba[:, 3] / 255.0
            intensity = _compute_shading(gn, double_sided=double_sided)[:, None]
            src_rgb = np.clip(rgba[:, :3] * intensity, 0.0, 255.0)

            remain = 1.0 - accum_a[hit_idx]
            accum_rgb[hit_idx] += (remain * src_a)[:, None] * src_rgb
            accum_a[hit_idx] += remain * src_a

            # Step active rays slightly past hit surface for next peel layer
            done = accum_a[hit_idx] >= 0.985
            active[hit_idx[done]] = False
            cont = ~done
            if np.any(cont):
                c_idx = hit_idx[cont]
                step_t = th[local_sel][cont] + 0.05
                cur_rays[c_idx, :3] += cur_rays[c_idx, 3:6] * step_t[:, None]

        base_canvas = accum_rgb + (1.0 - accum_a)[:, None] * base_canvas

    rgb_uint8 = np.clip(base_canvas, 0, 255).astype(np.uint8).reshape(Hs, Ws, 3)
    img = Image.fromarray(rgb_uint8)
    if ssaa > 1:
        img = img.resize((W, H), resample=Image.LANCZOS)

    if annotations:
        img = _draw_annotations_and_hud(img, project_3d, annotations)

    os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
    if output_png_path.lower().endswith((".jpg", ".jpeg")):
        img.convert("RGB").save(output_png_path, format="JPEG", quality=int(jpeg_quality))
    else:
        img.save(output_png_path, format="PNG")
    return output_png_path


def render_glb_to_image(
    glb_path: str,
    output_png_path: str,
    resolution=512,
    camera_pos: list = None,
    camera_target: list = None,
    fov_deg: float = 55.0,
    camera_up: list = None,
    rvec=None,
    tvec=None,
    cam_matrix_k=None,
    double_sided: bool = True,
    ssaa: int = 1,
    edge_lines: bool = True,
    annotations: dict = None,
    **kwargs,
):
    """
    Renders a 3D model (.glb, .gltf, .obj, .stl, .ply) to PNG/JPEG via pure Open3D CPU raycasting.
    Forwards any additional keyword arguments (cast_shadows, ao_samples, seam_lines, etc.) to
    `render_geometries_to_image()`.
    """
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"Model file not found: {glb_path}")
    geometries = extract_world_geometries(glb_path)
    return render_geometries_to_image(
        geometries,
        output_png_path,
        resolution=resolution,
        camera_pos=camera_pos,
        camera_target=camera_target,
        fov_deg=fov_deg,
        camera_up=camera_up,
        rvec=rvec,
        tvec=tvec,
        cam_matrix_k=cam_matrix_k,
        double_sided=double_sided,
        ssaa=ssaa,
        edge_lines=edge_lines,
        annotations=annotations,
        **kwargs,
    )


render_model_to_image = render_glb_to_image


def _detect_svg_css_background(svg_text: str):
    """Extracts inline CSS background / background-color from the root <svg> style attribute."""
    import re
    m = re.search(r'<svg\b[^>]*\bstyle\s*=\s*["\']([^"\']*)["\']', svg_text[:4096], re.IGNORECASE)
    if not m:
        return None
    bg_m = re.search(r'(?:^|;)\s*background(?:-color)?\s*:\s*([^;]+)', m.group(1), re.IGNORECASE)
    return bg_m.group(1).strip() if bg_m else None


def render_svg_to_png(
    svg_path_or_str: str,
    output_png_path: str,
    width: int = None,
    height: int = None,
    background: str = None,
) -> str:
    """
    Pure-Python SVG rasterization to PNG using resvg_py (zero browser / Chrome dependency).
    Honors inline root <svg style="background:..."> colors via Pillow alpha compositing.
    """
    import io
    import resvg_py
    from PIL import Image, ImageColor

    kwargs = {"sans_serif_family": "Helvetica", "font_family": "Helvetica"}
    if width is not None:
        kwargs["width"] = int(width)
    if height is not None:
        kwargs["height"] = int(height)

    is_file = os.path.exists(svg_path_or_str)
    if is_file:
        with open(svg_path_or_str, "r", encoding="utf-8") as f:
            svg_head = f.read(4096)
        png_bytes = resvg_py.svg_to_bytes(svg_path=os.path.abspath(svg_path_or_str), **kwargs)
    else:
        svg_head = svg_path_or_str[:4096]
        png_bytes = resvg_py.svg_to_bytes(svg_string=svg_path_or_str, **kwargs)

    bg_spec = background if background is not None else _detect_svg_css_background(svg_head)
    os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)

    if bg_spec and bg_spec.lower() not in ("none", "transparent"):
        try:
            rgb = ImageColor.getrgb(bg_spec)
            fg = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            canvas = Image.new("RGBA", fg.size, rgb[:3] + (255,))
            Image.alpha_composite(canvas, fg).convert("RGB").save(output_png_path)
            return output_png_path
        except ValueError:
            pass

    with open(output_png_path, "wb") as f:
        f.write(png_bytes)
    return output_png_path


def scan_exterior_wall_envelope(
    model_path: str,
    axis: str = "x",
    direction: int = 1,
    span_u: tuple = None,
    span_v: tuple = None,
    step_in: float = 1.0,
    standoff_in: float = 36.0,
) -> dict:
    """
    Orthographic ray-cast scanner from outside an exterior wall face inward.
    Captures protruding bumpouts/canted bay windows and recessed alcoves across the
    full wall envelope (avoiding thin plane-slice blind spots).
    """
    geometries = extract_world_geometries(model_path)
    if not geometries:
        raise ValueError("No valid triangle meshes found in model file.")

    ray_scene = o3d.t.geometry.RaycastingScene()
    verts_list = []
    for g in geometries:
        verts_list.append(g.vertices)
        v_tensor = o3d.core.Tensor(np.ascontiguousarray(g.vertices, dtype=np.float32))
        f_tensor = o3d.core.Tensor(np.ascontiguousarray(g.faces, dtype=np.int64))
        ray_scene.add_triangles(o3d.t.geometry.TriangleMesh(v_tensor, f_tensor))

    all_v = np.vstack(verts_list)
    bmin, bmax = np.min(all_v, axis=0), np.max(all_v, axis=0)

    axis = axis.lower()
    if axis == "x":
        u0, u1 = span_u if span_u else (float(bmin[2]), float(bmax[2]))
        v0, v1 = span_v if span_v else (float(bmin[1]), float(bmax[1]))
        origin_ax = (float(bmin[0]) - standoff_in) if direction > 0 else (float(bmax[0]) + standoff_in)
        u_coords = np.arange(u0, u1 + 1e-3, step_in, dtype=np.float32)
        v_coords = np.arange(v0, v1 + 1e-3, step_in, dtype=np.float32)
        uu, vv = np.meshgrid(u_coords, v_coords)
        origins = np.stack([np.full_like(uu, origin_ax), vv, uu], axis=-1).reshape(-1, 3)
        dirs = np.tile(np.array([float(direction), 0.0, 0.0], dtype=np.float32), (len(origins), 1))
    elif axis == "z":
        u0, u1 = span_u if span_u else (float(bmin[0]), float(bmax[0]))
        v0, v1 = span_v if span_v else (float(bmin[1]), float(bmax[1]))
        origin_ax = (float(bmin[2]) - standoff_in) if direction > 0 else (float(bmax[2]) + standoff_in)
        u_coords = np.arange(u0, u1 + 1e-3, step_in, dtype=np.float32)
        v_coords = np.arange(v0, v1 + 1e-3, step_in, dtype=np.float32)
        uu, vv = np.meshgrid(u_coords, v_coords)
        origins = np.stack([uu, vv, np.full_like(uu, origin_ax)], axis=-1).reshape(-1, 3)
        dirs = np.tile(np.array([0.0, 0.0, float(direction)], dtype=np.float32), (len(origins), 1))
    else:
        raise ValueError("axis must be 'x' or 'z'")

    rays = np.concatenate([origins, dirs], axis=-1)
    ans = ray_scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays, dtype=np.float32)))
    t_hit = ans["t_hit"].numpy().reshape(len(v_coords), len(u_coords))
    geom_ids = ans["geometry_ids"].numpy().reshape(len(v_coords), len(u_coords))
    hit_coord = np.where(np.isfinite(t_hit), origin_ax + direction * t_hit, np.nan)
    return {
        "axis": axis,
        "direction": direction,
        "u_coords": u_coords,
        "v_coords": v_coords,
        "hit_coord": hit_coord,
        "geometry_ids": geom_ids,
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python renderer.py <model.glb|model.obj|file.svg> <output.png> [resolution] [camera_json]")
        sys.exit(1)

    src = sys.argv[1]
    out_png = sys.argv[2]
    if src.lower().endswith(".svg"):
        render_svg_to_png(src, out_png)
        print(f"Rendered SVG: {out_png}")
        sys.exit(0)

    res = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 512
    cam_pos = cam_target = camera_up = rvec = tvec = cam_matrix_k = annotations = None
    fov_deg = 55.0

    if len(sys.argv) > 4 and os.path.exists(sys.argv[4]):
        with open(sys.argv[4], "r") as f:
            cam_data = json.load(f)
            cam_pos = cam_data.get("position")
            cam_target = cam_data.get("target")
            camera_up = cam_data.get("up")
            fov_deg = cam_data.get("fov", 55.0)
            rvec = cam_data.get("rvec")
            tvec = cam_data.get("tvec")
            cam_matrix_k = cam_data.get("K")
            annotations = cam_data.get("annotations")

    render_glb_to_image(
        src, out_png, resolution=res,
        camera_pos=cam_pos, camera_target=cam_target, camera_up=camera_up, fov_deg=fov_deg,
        rvec=rvec, tvec=tvec, cam_matrix_k=cam_matrix_k, annotations=annotations,
    )
    print(f"Rendered: {out_png}")
