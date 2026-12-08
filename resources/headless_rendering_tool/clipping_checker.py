#!/usr/bin/env python3
"""
Automated 3D Mesh Clipping and Collision Checker.
Uses FCL (Flexible Collision Library) via Trimesh to detect intersecting components,
clipping penetrations, and illegal geometric collisions.
"""

import sys
import os
import trimesh
from trimesh.collision import CollisionManager
import numpy as np

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOL_DIR not in sys.path:
    sys.path.insert(0, TOOL_DIR)
import metadata_checker


def check_model_clipping(glb_path: str, tolerance_inches: float = 0.05) -> list:
    """
    Checks all components in a GLB file for geometric collisions/penetrations.
    Returns a list of warning messages for clipping components.
    """
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"Model file not found: {glb_path}")

    scene = trimesh.load(glb_path, force='scene')
    geometries = {}

    for name in scene.geometry:
        wm = metadata_checker.get_world_mesh(scene, name)
        if wm is not None and len(wm.faces) > 0:
            geometries[name] = wm

    if len(geometries) < 2:
        return []

    cm = CollisionManager()
    for name, g in geometries.items():
        cm.add_object(name, g)

    is_colliding, pairs = cm.in_collision_internal(return_names=True)
    warnings = []

    if not is_colliding:
        return warnings

    # Analyze colliding pairs
    for name_a, name_b in pairs:
        # Check if one is the ground/terrain and the other is a post/foundation
        # Posts or foundation resting on/in ground is standard construction
        a_lower = name_a.lower()
        b_lower = name_b.lower()
        if "ground" in a_lower or "ground" in b_lower:
            # Ground intersection with foundation or posts is normal footings
            continue

        # If both components are out-of-scope reference geometry, ignore composite massing overlaps
        meta_a = geometries[name_a].metadata.get('extras', {})
        meta_b = geometries[name_b].metadata.get('extras', {})
        if meta_a.get('scope') == 'out-of-scope' and meta_b.get('scope') == 'out-of-scope':
            continue
        
        # Calculate AABB intersection depth
        bounds_a = geometries[name_a].bounds
        bounds_b = geometries[name_b].bounds
        
        # Overlap along each axis
        overlap_min = np.maximum(bounds_a[0], bounds_b[0])
        overlap_max = np.minimum(bounds_a[1], bounds_b[1])
        overlap_dim = overlap_max - overlap_min

        if np.all(overlap_dim > tolerance_inches):
            # True penetration
            max_pen = np.min(overlap_dim)
            desc_a = geometries[name_a].metadata.get('extras', {}).get('description', name_a)
            desc_b = geometries[name_b].metadata.get('extras', {}).get('description', name_b)
            warnings.append({
                "component_a": name_a,
                "component_b": name_b,
                "description_a": desc_a,
                "description_b": desc_b,
                "penetration_depth_in": round(float(max_pen), 2),
                "message": f"Clipping detected: '{name_a}' penetrates '{name_b}' by ~{round(float(max_pen), 2)}\""
            })

    return warnings

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python clipping_checker.py <model.glb> [tolerance_inches]")
        sys.exit(1)

    path = sys.argv[1]
    tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    results = check_model_clipping(path, tolerance_inches=tol)

    if not results:
        print("PASS: No clipping or collisions detected between components.")
        sys.exit(0)
    else:
        print(f"WARNING: Found {len(results)} clipping issue(s):")
        for w in results:
            print(f" - {w['message']}")
        sys.exit(2)
