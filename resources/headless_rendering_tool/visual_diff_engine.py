#!/usr/bin/env python3
"""
Occlusion-Aware Visual Diff Engine.

Extracts visible-only silhouette and crease edges from a 3D GLB/OBJ model using Open3D
raycasting depth and normal buffers, overlays them cleanly onto a calibrated reference
photograph, and computes edge-alignment residual metrics against Canny photo edges.
Supports optional mesh-name prefix filtering (`include_prefixes`).
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
import open3d as o3d
import trimesh

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOL_DIR not in sys.path:
    sys.path.insert(0, TOOL_DIR)

import metadata_checker
from renderer import render_glb_to_image


def render_visible_edges_overlay(
    glb_path: str,
    photo_path: str,
    camera_json_path: str,
    output_png_path: str,
    include_prefixes: list = None,
    depth_thresh_in: float = 8.0,
    normal_dot_thresh: float = 0.90,
    edge_color: tuple = (255, 255, 0),  # Cyan (BGR)
    line_thickness: int = 2,
) -> dict:
    """
    Renders occlusion-aware visible edges of the 3D model directly onto a reference photograph.
    Hidden/occluded edges are completely suppressed. Optionally restrict highlighted edges
    to geometries whose names match any prefix in `include_prefixes`.
    """
    photo = cv2.imread(photo_path)
    if photo is None:
        raise FileNotFoundError(f"Could not load photo: {photo_path}")
    H, W = photo.shape[:2]

    with open(camera_json_path, "r", encoding="utf-8") as f:
        cam_data = json.load(f)

    scene = trimesh.load(glb_path, force="scene")
    ray_scene = o3d.t.geometry.RaycastingScene()

    selected_geom_ids = set()
    geom_idx = 0
    prefixes = [p for p in (include_prefixes or []) if p]

    for name in scene.geometry:
        g = metadata_checker.get_world_mesh(scene, name)
        if g is None or len(g.faces) == 0:
            continue
        in_selection = True if not prefixes else any(name.startswith(p) for p in prefixes)
        if in_selection:
            selected_geom_ids.add(geom_idx)
        m = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(np.ascontiguousarray(g.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(g.faces, dtype=np.int64)),
        )
        ray_scene.add_triangles(m)
        geom_idx += 1

    rvec_arr = np.array(cam_data["rvec"], dtype=np.float64)
    tvec_arr = np.array(cam_data["tvec"], dtype=np.float64)
    K_arr = np.array(cam_data["K"], dtype=np.float64)
    R_w2c, _ = cv2.Rodrigues(rvec_arr)
    R_c2w = R_w2c.T
    pos = (-R_c2w @ tvec_arr.flatten()).astype(np.float32)

    fx, fy = K_arr[0, 0], K_arr[1, 1]
    cx, cy = K_arr[0, 2], K_arr[1, 2]

    u_coords = np.arange(W, dtype=np.float32) + 0.5
    v_coords = np.arange(H, dtype=np.float32) + 0.5
    u_grid, v_grid = np.meshgrid(u_coords, v_coords)

    dirs_c = np.stack([(u_grid - cx) / fx, (v_grid - cy) / fy, np.ones_like(u_grid)], axis=-1)
    dirs = dirs_c @ R_c2w.T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    origins = np.broadcast_to(pos, dirs.shape)
    rays = np.concatenate([origins, dirs], axis=-1).reshape(-1, 6)
    ans = ray_scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays, dtype=np.float32)))

    hits = ans["t_hit"].numpy().reshape(H, W)
    normals = ans["primitive_normals"].numpy().reshape(H, W, 3)
    geom_ids = ans["geometry_ids"].numpy().reshape(H, W)
    hit_mask = np.isfinite(hits)

    # 1. Depth discontinuity edges (silhouettes)
    depth = hits.copy()
    depth[~hit_mask] = 1e6
    edge_mask = np.zeros((H, W), dtype=bool)
    edge_mask[:, :-1] |= np.abs(depth[:, 1:] - depth[:, :-1]) > depth_thresh_in
    edge_mask[:-1, :] |= np.abs(depth[1:, :] - depth[:-1, :]) > depth_thresh_in

    # 2. Normal crease edges (surface angle discontinuities, winding-invariant via abs)
    norm_dot_x = np.abs(np.sum(normals[:, 1:] * normals[:, :-1], axis=-1))
    norm_dot_y = np.abs(np.sum(normals[1:, :] * normals[:-1, :], axis=-1))
    edge_mask[:, :-1] |= (norm_dot_x < normal_dot_thresh) & hit_mask[:, :-1] & hit_mask[:, 1:]
    edge_mask[:-1, :] |= (norm_dot_y < normal_dot_thresh) & hit_mask[:-1, :] & hit_mask[1:, :]

    # 3. Optional geometry prefix filter
    if prefixes and selected_geom_ids:
        sec_mask = np.isin(geom_ids, list(selected_geom_ids))
        sec_dil = cv2.dilate(sec_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))) > 0
        edge_mask &= sec_dil

    edge_u8 = edge_mask.astype(np.uint8) * 255
    if line_thickness > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_thickness, line_thickness))
        edge_u8 = cv2.dilate(edge_u8, kernel)

    vis = photo.copy()
    vis[edge_u8 > 0] = list(edge_color)

    os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
    cv2.imwrite(output_png_path, vis)

    # Compute alignment residual metrics against Canny photo edges
    gray_photo = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    photo_edges = cv2.Canny(cv2.GaussianBlur(gray_photo, (5, 5), 1.0), 50, 150)
    dist_map = cv2.distanceTransform(cv2.bitwise_not(photo_edges), cv2.DIST_L2, 3)

    wire_y, wire_x = np.where(edge_u8 > 0)
    if len(wire_y) > 0:
        residuals = dist_map[wire_y, wire_x]
        mean_res = float(np.mean(residuals))
        median_res = float(np.median(residuals))
        pct_5px = float(np.mean(residuals <= 5.0) * 100.0)
    else:
        mean_res, median_res, pct_5px = 999.0, 999.0, 0.0

    return {
        "output_path": output_png_path,
        "mean_residual_px": round(mean_res, 2),
        "median_residual_px": round(median_res, 2),
        "pct_aligned_under_5px": round(pct_5px, 1),
        "total_edge_pixels": int(len(wire_y)),
    }


def run_visual_diff(
    glb_path: str,
    photo_path: str,
    camera_json_path: str,
    output_dir: str,
    include_prefixes: list = None,
) -> dict:
    """Generate visible-edge overlay, calibrated 3D render, and 50/50 alpha blend."""
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(photo_path))[0]

    edge_out = os.path.join(output_dir, f"{base_name}_visible_edges.png")
    metrics = render_visible_edges_overlay(
        glb_path, photo_path, camera_json_path, edge_out, include_prefixes=include_prefixes
    )

    render_out = os.path.join(output_dir, f"{base_name}_render.png")
    photo = cv2.imread(photo_path)
    H, W = photo.shape[:2]
    with open(camera_json_path, "r", encoding="utf-8") as f:
        cam_data = json.load(f)

    render_glb_to_image(
        glb_path,
        render_out,
        resolution=(W, H),
        rvec=cam_data.get("rvec"),
        tvec=cam_data.get("tvec"),
        cam_matrix_k=cam_data.get("K"),
    )
    rendered_img = cv2.imread(render_out)
    alpha_blend = cv2.addWeighted(photo, 0.5, rendered_img, 0.5, 0)
    alpha_path = os.path.join(output_dir, f"{base_name}_alpha_blend.png")
    cv2.imwrite(alpha_path, alpha_blend)

    metrics["render"] = render_out
    metrics["alpha_blend"] = alpha_path
    metrics["visible_edges"] = edge_out
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Occlusion-Aware 3D-to-Photo Visual Diff Engine")
    parser.add_argument("model", help="Path to model.glb")
    parser.add_argument("photo", help="Path to calibrated reference photograph")
    parser.add_argument("camera_json", help="Path to camera JSON from camera_calibrator.py")
    parser.add_argument("output_dir", help="Directory for output overlays")
    parser.add_argument("--prefixes", default="", help="Optional comma-separated mesh name prefixes to highlight")
    args = parser.parse_args()

    prefixes = [p.strip() for p in args.prefixes.split(",") if p.strip()] or None
    res = run_visual_diff(args.model, args.photo, args.camera_json, args.output_dir, include_prefixes=prefixes)
    print("Occlusion-Aware Visual Diff Complete:")
    print(f" - Visible Edge Overlay: {res['visible_edges']}")
    print(f" - Alpha Blend:          {res['alpha_blend']}")
    print(f" - Mean Edge Residual:   {res['mean_residual_px']} px")
    print(f" - Edge Alignment (<5px): {res['pct_aligned_under_5px']}%")
