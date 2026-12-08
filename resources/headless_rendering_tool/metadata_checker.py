#!/usr/bin/env python3
"""
Automated glTF Component Metadata Checker.
Validates that all in-scope components in model.glb have all required metadata fields populated.
Out-of-scope components (sub-components or existing reference geometry) are ignored.
"""

import sys
import os
import json
import trimesh
import numpy as np


# Known reference prefixes/names that default to out-of-scope unless explicitly marked
REFERENCE_PREFIXES = ("ground", "house", "porch", "roof", "door", "window")

# Mandatory fields required for ALL in-scope components
COMMON_MANDATORY_FIELDS = [
    "name",
    "type",
    "description",
    "material"
]

# Type-specific mandatory fields
TYPE_MANDATORY_FIELDS = {
    "fence_post": ["lumber_size", "length"],
    "fence_rail": ["lumber_size", "length"],
    "fence_picket": ["lumber_size", "length"],
    "connector": ["connector_type", "hardware_spec", "connects", "fasteners"],
    "gate": ["hardware_spec"]
}

def is_in_scope(name: str, meta: dict) -> bool:
    """
    Determines if a component is in-scope for metadata validation.
    """
    scope = meta.get("scope")
    if scope == "in-scope":
        return True
    if scope == "out-of-scope":
        return False

    # If no explicit scope tag:
    # Components with modeled types are in-scope
    comp_type = meta.get("type", "")
    if comp_type in TYPE_MANDATORY_FIELDS:
        return True

    # Check name against reference prefixes
    name_lower = name.lower()
    for ref in REFERENCE_PREFIXES:
        if name_lower.startswith(ref):
            return False

    return False

def validate_component_metadata(name: str, meta: dict, all_component_names: set = None) -> list:
    """
    Validates a single in-scope component metadata dict.
    Returns list of error messages for missing or invalid fields.
    """
    errors = []

    # Check common fields
    for field in COMMON_MANDATORY_FIELDS:
        val = meta.get(field)
        if not val or not str(val).strip():
            errors.append(f"Missing mandatory field '{field}'")

    # Check type-specific fields
    comp_type = meta.get("type")
    if comp_type in TYPE_MANDATORY_FIELDS:
        for field in TYPE_MANDATORY_FIELDS[comp_type]:
            val = meta.get(field)
            if field == "connects":
                if not isinstance(val, (list, tuple)) or len(val) == 0:
                    errors.append(f"Field 'connects' must be a non-empty list of connected component names")
                elif all_component_names:
                    for target in val:
                        if target not in all_component_names:
                            errors.append(f"Field 'connects' references unknown component '{target}'")
            elif not val or not str(val).strip():
                errors.append(f"Missing mandatory field '{field}' for component type '{comp_type}'")

    return errors

def get_world_mesh(scene: trimesh.Scene, name: str):
    """Retrieves geometry transformed to world coordinate space."""
    if name not in scene.geometry:
        return None
    geom = scene.geometry[name]
    if not isinstance(geom, trimesh.Trimesh) or len(geom.vertices) == 0:
        return None

    transform = np.eye(4)
    if name in scene.graph.nodes:
        transform = scene.graph.get(name)[0]
    elif hasattr(scene.graph, 'nodes_geometry') and name in scene.graph.nodes_geometry:
        for node, g_name in scene.graph.nodes_geometry.items():
            if g_name == name:
                transform = scene.graph.get(node)[0]
                break

    g_copy = geom.copy()
    g_copy.apply_transform(transform)
    return g_copy

def check_components_touching(geom_a: trimesh.Trimesh, geom_b: trimesh.Trimesh, tolerance_inches: float = 0.25):
    """
    Checks if two geometries are touching or penetrating in 3D space.
    Uses FCL CollisionManager for exact mesh-mesh distance and collision.
    Returns (is_touching: bool, distance: float).
    """
    try:
        from trimesh.collision import CollisionManager
        cm1 = CollisionManager()
        cm1.add_object('a', geom_a)
        cm2 = CollisionManager()
        cm2.add_object('b', geom_b)

        if cm1.in_collision_other(cm2):
            return True, 0.0

        dist = cm1.min_distance_other(cm2)
        return (dist <= tolerance_inches), float(dist)
    except Exception:
        # Fallback to AABB distance
        bounds_a = geom_a.bounds
        bounds_b = geom_b.bounds
        gaps = np.maximum(0.0, np.maximum(bounds_a[0] - bounds_b[1], bounds_b[0] - bounds_a[1]))
        aabb_dist = float(np.linalg.norm(gaps))
        return (aabb_dist <= tolerance_inches), aabb_dist

def check_model_metadata(glb_path: str, tolerance_inches: float = 0.25) -> dict:
    """
    Scans model.glb and validates:
    1. Mandatory metadata fields for all in-scope components.
    2. Structural connectivity invariant: in-scope non-connectors must be connected by at least one connector.
    3. Physical contact invariant: all components joined by a connector (in-scope or out-of-scope)
       must actually touch the connector in the 3D model geometry.
    Returns summary dict with pass/fail status and errors.
    """
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"Model file not found: {glb_path}")

    scene = trimesh.load(glb_path, force='scene')
    total_components = len(scene.geometry)
    all_names = set(scene.geometry.keys())
    in_scope_count = 0
    out_of_scope_count = 0
    issues = {}
    # First pass: validate individual metadata and collect connector connections
    in_scope_non_connectors = []
    connected_targets = set()

    for name, geom in scene.geometry.items():
        meta = geom.metadata.get('extras', {})
        if is_in_scope(name, meta):
            in_scope_count += 1
            comp_type = meta.get('type')
            if comp_type == 'connector':
                for target in meta.get('connects', []):
                    connected_targets.add(target)
            else:
                in_scope_non_connectors.append((name, meta))

            errs = validate_component_metadata(name, meta, all_component_names=all_names)
            if errs:
                issues[name] = {
                    "description": meta.get("description", name),
                    "errors": errs,
                    "metadata": meta
                }
        else:
            out_of_scope_count += 1

    # Second pass: Enforce Structural Connectivity Invariant
    # Every in-scope non-connector component must be referenced in at least one connector's 'connects' list
    for name, meta in in_scope_non_connectors:
        if name not in connected_targets:
            conn_err = f"Structural connectivity invariant violation: In-scope component '{name}' is not joined by any connector (must be referenced in at least one connector's 'connects' list)"
            if name in issues:
                issues[name]["errors"].append(conn_err)
            else:
                issues[name] = {
                    "description": meta.get("description", name),
                    "errors": [conn_err],
                    "metadata": meta
                }

    # Third pass: Enforce Physical Contact Invariant
    # If multiple components are connected with a connector (in-scope or out-of-scope),
    # every target component must actually touch the connector in the model geometry.
    for name, geom in scene.geometry.items():
        meta = geom.metadata.get('extras', {})
        connects = meta.get('connects')
        if meta.get('type') == 'connector' or (isinstance(connects, (list, tuple)) and len(connects) > 0):
            mesh_conn = get_world_mesh(scene, name)
            if mesh_conn is None:
                continue
            for target in connects:
                if target not in scene.geometry:
                    continue  # Handled in metadata validation pass
                mesh_target = get_world_mesh(scene, target)
                if mesh_target is None:
                    continue
                is_touching, dist = check_components_touching(mesh_conn, mesh_target, tolerance_inches=tolerance_inches)
                if not is_touching:
                    touch_err = (
                        f"Physical contact invariant violation: Connected component '{target}' does not touch "
                        f"connector '{name}' in the 3D model (distance: {dist:.2f}\", allowed tolerance: {tolerance_inches:.2f}\")"
                    )
                    if name in issues:
                        issues[name]["errors"].append(touch_err)
                    else:
                        issues[name] = {
                            "description": meta.get("description", name),
                            "errors": [touch_err],
                            "metadata": meta
                        }

    return {
        "passed": len(issues) == 0,
        "total_components": total_components,
        "in_scope_components": in_scope_count,
        "out_of_scope_components": out_of_scope_count,
        "connected_components_count": len(connected_targets),
        "issues": issues
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python metadata_checker.py <model.glb> [tolerance_inches]")
        sys.exit(1)

    path = sys.argv[1]
    tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    result = check_model_metadata(path, tolerance_inches=tol)

    print(f"Metadata & Connectivity Validation Summary for: {os.path.basename(path)}")
    print(f" - Total Geometries: {result['total_components']}")
    print(f" - In-Scope Components: {result['in_scope_components']}")
    print(f" - Out-of-Scope Components: {result['out_of_scope_components']}")
    print(f" - Contact Tolerance: {tol}\"")

    if result["passed"]:
        print("PASS: All in-scope components satisfy mandatory metadata and physical contact requirements.")
        sys.exit(0)
    else:
        print(f"\nFAIL: Found {len(result['issues'])} component(s) with validation issues:")
        for name, data in result["issues"].items():
            print(f"  • [{name}] ({data['description']}):")
            for err in data["errors"]:
                print(f"     - {err}")
        sys.exit(2)

