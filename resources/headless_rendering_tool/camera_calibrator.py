#!/usr/bin/env python3
"""
General-Purpose Camera Pose Calibrator & Photo-to-3D Plane Measurer (PnP).

Solves camera extrinsics (R, t / position, target, up) and intrinsics (focal length,
principal point, optional k1 radial distortion) from 3D-model-to-2D-photo landmark
correspondences. Outputs JSON camera configs directly consumable by `renderer.py`,
supports reprojection validation overlays, and back-projects photo pixels onto known
3D architectural planes (`backproject_to_plane`) for accurate photo-based measurement.
"""

import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import least_squares


def _lookat_to_rvec_tvec(cam_pos: np.ndarray, target: np.ndarray, up_vec=(0.0, 1.0, 0.0)):
    """Convert world look-at vectors to OpenCV (rvec, tvec)."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    forward /= max(np.linalg.norm(forward), 1e-8)
    up = np.asarray(up_vec, dtype=np.float64)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    R_c2w = np.column_stack([right, -cam_up, forward])
    R_w2c = R_c2w.T
    rvec, _ = cv2.Rodrigues(R_w2c)
    tvec = -R_w2c @ np.asarray(cam_pos, dtype=np.float64)
    return rvec, tvec


def solve_camera_pose(
    object_points: np.ndarray,
    image_points: np.ndarray,
    image_shape: tuple,  # (height, width)
    initial_fov_deg: float = 65.0,
    optimize_fov: bool = True,
    optimize_distortion: bool = False,
    weights: np.ndarray = None,
    init_cam_pos: list = None,
    init_target: list = None,
    fov_range_deg: tuple = (35.0, 110.0),
) -> dict:
    """
    Solve camera extrinsics (R, t) and intrinsics (focal length / FOV, optional k1)
    from N >= 4 (N >= 6 recommended) 3D-to-2D landmark correspondences.

    Args:
        object_points: (N, 3) 3D landmark coordinates in model units (inches).
        image_points:  (N, 2) 2D pixel coordinates (u, v) in the photograph.
        image_shape:   (H, W) tuple of image height and width in pixels.
        initial_fov_deg: Initial horizontal FOV guess in degrees.
        optimize_fov:  Sweep and refine focal length / FOV if True.
        optimize_distortion: Jointly optimize principal point and radial k1 (requires >= 6 points).
        weights:       Optional (N,) per-landmark weights for weighted least-squares refinement.
        init_cam_pos:  Optional [x, y, z] extrinsic initial guess.
        init_target:   Optional [x, y, z] look-at target for extrinsic initial guess.
        fov_range_deg: (min_fov, max_fov) bounds in degrees when optimizing FOV.
    """
    H, W = int(image_shape[0]), int(image_shape[1])
    cx, cy = W / 2.0, H / 2.0

    obj_pts = np.ascontiguousarray(object_points, dtype=np.float64)
    img_pts = np.ascontiguousarray(image_points, dtype=np.float64)
    n_pts = len(obj_pts)
    if n_pts < 4:
        raise ValueError(f"At least 4 point correspondences required (got {n_pts}).")

    w_arr = (
        np.ones(n_pts, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).reshape(-1)
    )

    use_guess = init_cam_pos is not None and init_target is not None
    if use_guess:
        init_rvec, init_tvec = _lookat_to_rvec_tvec(init_cam_pos, init_target)
    else:
        init_rvec = init_tvec = None

    dist_zero = np.zeros(4, dtype=np.float64)

    def eval_fov(fov_deg: float):
        f = (W / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        if use_guess:
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts,
                img_pts,
                K,
                dist_zero,
                rvec=init_rvec.copy(),
                tvec=init_tvec.copy(),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        else:
            flag = cv2.SOLVEPNP_EPNP if n_pts >= 6 else cv2.SOLVEPNP_ITERATIVE
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist_zero, flags=flag)
        if not ok:
            return 1e9, None, None, None
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, dist_zero, rvec, tvec)
        except Exception:
            pass
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist_zero)
        proj = proj.reshape(-1, 2)
        err = float(np.sqrt(np.mean(np.sum(((proj - img_pts) * w_arr[:, None]) ** 2, axis=1))))
        return err, rvec, tvec, K

    if optimize_fov:
        best = (1e9, None, None, None, initial_fov_deg)
        lo_fov, hi_fov = float(fov_range_deg[0]), float(fov_range_deg[1])
        steps = max(10, int(round(hi_fov - lo_fov)) + 1)
        for cand_fov in np.linspace(lo_fov, hi_fov, steps):
            err, rvec, tvec, K = eval_fov(float(cand_fov))
            if err < best[0]:
                best = (err, rvec, tvec, K, float(cand_fov))
        _, best_rvec, best_tvec, best_K, _ = best
    else:
        _, best_rvec, best_tvec, best_K = eval_fov(initial_fov_deg)

    if best_rvec is None:
        raise RuntimeError("PnP camera pose solver failed to find a valid solution.")

    f0 = float(best_K[0, 0])
    k1 = 0.0
    if optimize_distortion and n_pts >= 6:
        # Jointly refine (rvec, tvec, f, cx, cy, k1) with bounded weighted least squares
        f_min = (W / 2.0) / np.tan(np.radians(fov_range_deg[1]) / 2.0)
        f_max = (W / 2.0) / np.tan(np.radians(fov_range_deg[0]) / 2.0)
        cx_pad, cy_pad = W * 0.08, H * 0.08

        def _proj(params):
            K_p = np.array([[params[6], 0.0, params[7]], [0.0, params[6], params[8]], [0.0, 0.0, 1.0]])
            dist_p = np.array([params[9], 0.0, 0.0, 0.0])
            p2, _ = cv2.projectPoints(obj_pts, params[:3], params[3:6], K_p, dist_p)
            return p2.reshape(-1, 2)

        x0 = np.concatenate([best_rvec.ravel(), best_tvec.ravel(), [f0, cx, cy, 0.0]])
        lb = [-np.inf] * 6 + [f_min, cx - cx_pad, cy - cy_pad, -0.20]
        ub = [np.inf] * 6 + [f_max, cx + cx_pad, cy + cy_pad, 0.20]
        opt = least_squares(
            lambda x: ((_proj(x) - img_pts) * w_arr[:, None]).ravel(),
            x0,
            bounds=(lb, ub),
        )
        p = opt.x
        best_rvec = p[:3].reshape(3, 1)
        best_tvec = p[3:6].reshape(3, 1)
        best_K = np.array([[p[6], 0.0, p[7]], [0.0, p[6], p[8]], [0.0, 0.0, 1.0]], dtype=np.float64)
        k1 = float(p[9])
    else:
        best_rvec, best_tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, best_K, dist_zero, best_rvec, best_tvec)

    dist_coeffs = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)
    proj, _ = cv2.projectPoints(obj_pts, best_rvec, best_tvec, best_K, dist_coeffs)
    proj = proj.reshape(-1, 2)
    errs = np.linalg.norm(proj - img_pts, axis=1)
    final_rmse = float(np.sqrt(np.mean(errs ** 2)))

    R_w2c, _ = cv2.Rodrigues(best_rvec)
    R_c2w = R_w2c.T
    cam_pos = -R_c2w @ best_tvec.flatten()
    forward_world = R_c2w @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up_world = R_c2w @ np.array([0.0, -1.0, 0.0], dtype=np.float64)

    # Set look-at target at mean scene depth along the optical axis
    mean_depth = float(np.mean(np.dot(obj_pts - cam_pos[None, :], forward_world)))
    target_dist = max(10.0, mean_depth)
    cam_target = cam_pos + forward_world * target_dist
    final_fov = float(2.0 * np.degrees(np.arctan((W / 2.0) / best_K[0, 0])))

    return {
        "position": [round(float(x), 2) for x in cam_pos],
        "target": [round(float(x), 2) for x in cam_target],
        "up": [round(float(x), 4) for x in up_world],
        "fov": round(final_fov, 2),
        "reprojection_rmse_px": round(final_rmse, 2),
        "reprojection_median_px": round(float(np.median(errs)), 2),
        "rvec": [float(x) for x in best_rvec.flatten()],
        "tvec": [float(x) for x in best_tvec.flatten()],
        "K": best_K.tolist(),
        "dist_coeffs": dist_coeffs.tolist(),
    }


def backproject_to_plane(
    camera_result: dict,
    u: float,
    v: float,
    axis: str = "x",
    plane_val: float = 0.0,
) -> np.ndarray:
    """
    Back-project a 2D pixel coordinate (u, v) from a calibrated photograph onto an
    axis-aligned 3D plane (`x = plane_val`, `y = plane_val`, or `z = plane_val`)
    to measure real-world 3D feature coordinates directly from photos.
    """
    axis_map = {"x": 0, "y": 1, "z": 2}
    ax_idx = axis_map[axis.lower()]
    rvec = np.array(camera_result["rvec"], dtype=np.float64)
    tvec = np.array(camera_result["tvec"], dtype=np.float64)
    K = np.array(camera_result["K"], dtype=np.float64)
    dist = np.array(camera_result.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)

    R_w2c, _ = cv2.Rodrigues(rvec)
    C = -R_w2c.T @ tvec.flatten()
    norm = cv2.undistortPoints(np.array([[[float(u), float(v)]]], dtype=np.float64), K, dist)[0, 0]
    ray_w = R_w2c.T @ np.array([norm[0], norm[1], 1.0], dtype=np.float64)
    if abs(ray_w[ax_idx]) < 1e-8:
        raise ValueError(f"Camera ray is parallel to plane {axis}={plane_val}.")
    s = (float(plane_val) - C[ax_idx]) / ray_w[ax_idx]
    return C + s * ray_w


def draw_reprojection_validation(
    image_path: str,
    output_path: str,
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_result: dict,
):
    """Draw measured (red) vs reprojected (green) landmark points on the reference image."""
    img = cv2.imread(image_path)
    if img is None:
        return

    rvec = np.array(camera_result["rvec"], dtype=np.float64)
    tvec = np.array(camera_result["tvec"], dtype=np.float64)
    K = np.array(camera_result["K"], dtype=np.float64)
    dist = np.array(camera_result.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)

    proj, _ = cv2.projectPoints(object_points, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)

    for idx, pt in enumerate(image_points):
        p = (int(round(pt[0])), int(round(pt[1])))
        cv2.circle(img, p, 6, (0, 0, 255), -1)
        cv2.putText(img, f"M{idx+1}", (p[0] + 8, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    for idx, pt in enumerate(proj):
        p = (int(round(pt[0])), int(round(pt[1])))
        cv2.drawMarker(img, p, (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, f"P{idx+1}", (p[0] + 8, p[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    for m, p in zip(image_points, proj):
        cv2.line(img, (int(round(m[0])), int(round(m[1]))), (int(round(p[0])), int(round(p[1]))), (0, 255, 255), 1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, img)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python camera_calibrator.py <landmarks.json> <output_camera.json> [validation_overlay.png]")
        sys.exit(1)

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        data = json.load(f)

    img_path = data["image_path"]
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: could not load image: {img_path}")
        sys.exit(1)

    H, W = img.shape[:2]
    obj_pts = np.array(data["object_points_3d"], dtype=np.float64)
    img_pts = np.array(data["image_points_2d"], dtype=np.float64)
    weights = np.array(data["weights"], dtype=np.float64) if "weights" in data else None

    res = solve_camera_pose(
        obj_pts,
        img_pts,
        (H, W),
        initial_fov_deg=data.get("initial_fov_deg", 65.0),
        optimize_fov=data.get("optimize_fov", True),
        optimize_distortion=data.get("optimize_distortion", False),
        weights=weights,
        init_cam_pos=data.get("init_cam_pos"),
        init_target=data.get("init_target"),
    )
    print("PnP Calibration Results:")
    print(f" - Reprojection RMSE:   {res['reprojection_rmse_px']} px (median: {res['reprojection_median_px']} px)")
    print(f" - Optimal FOV:         {res['fov']} deg")
    print(f" - Camera Position:     {res['position']}")
    print(f" - Camera Target:       {res['target']}")
    print(f" - Camera Up:           {res['up']}")

    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved camera config: {sys.argv[2]}")

    if len(sys.argv) > 3:
        draw_reprojection_validation(img_path, sys.argv[3], obj_pts, img_pts, res)
        print(f"Saved reprojection overlay: {sys.argv[3]}")
