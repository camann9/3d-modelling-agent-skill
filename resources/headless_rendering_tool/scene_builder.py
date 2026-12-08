#!/usr/bin/env python3
"""
Procedural 3D Scene Builder and Component Manager.
Convention: Working units are in inches.
Lumber dimensions follow standard US nominal/actual sizing (4x4, 2x4, 1x6).
Component metadata (dimensions, materials, types, descriptions) is embedded
directly into glTF extras as the primary source of truth.
"""

import os
import json
import numpy as np
import trimesh
from trimesh.exchange import gltf

# Standard US Lumber actual dimensions (in inches)
LUMBER_ACTUAL = {
    "1x2": (0.75, 1.5),
    "1x3": (0.75, 2.5),
    "1x4": (0.75, 3.5),
    "1x6": (0.75, 5.5),
    "1x8": (0.75, 7.25),
    "2x2": (1.5, 1.5),
    "2x3": (1.5, 2.5),
    "2x4": (1.5, 3.5),
    "2x6": (1.5, 5.5),
    "2x8": (1.5, 7.25),
    "2x10": (1.5, 9.25),
    "2x12": (1.5, 11.25),
    "4x4": (3.5, 3.5),
    "4x6": (3.5, 5.5),
    "6x6": (5.5, 5.5),
}

class SceneBuilder:
    def __init__(self, workspace_dir: str = None):
        if workspace_dir is None:
            active_proj = (
                os.environ.get("MODEL3D_PROJECT")
                or os.environ.get("AGY_3D_PROJECT")
                or "default"
            ).strip()
            # Prefer current working directory first so the skill works from any install path
            cwd = os.getcwd()
            resolved = None
            for cand in (
                os.path.join(cwd, "projects", active_proj),
                os.path.join(cwd, active_proj),
            ):
                if os.path.isdir(cand):
                    resolved = cand
                    break
            if resolved is None:
                cur = os.path.dirname(os.path.abspath(__file__))
                for _ in range(6):
                    cand = os.path.join(cur, "projects", active_proj)
                    if os.path.isdir(cand):
                        resolved = cand
                        break
                    parent = os.path.dirname(cur)
                    if parent == cur:
                        break
                    cur = parent
            workspace_dir = resolved or os.path.join(cwd, "projects", active_proj)
        self.workspace_dir = os.path.abspath(workspace_dir)
        self.model_path = os.path.join(self.workspace_dir, "model.glb")
        self.preview_path = os.path.join(self.workspace_dir, "preview.png")

        self.scene = trimesh.Scene()
        self.elements = {} # name -> metadata

    def load_model(self) -> bool:
        """Loads existing model.glb from project directory"""
        if os.path.exists(self.model_path):
            self.scene = trimesh.load(self.model_path, force='scene')
            # Extract existing metadata
            for name, geom in self.scene.geometry.items():
                if hasattr(geom, 'metadata') and 'extras' in geom.metadata:
                    self.elements[name] = geom.metadata['extras']
            return True
        return False

    def add_mesh_with_metadata(self, name: str, mesh: trimesh.Trimesh, metadata: dict, color: list = None):
        """Attaches metadata and color to mesh and registers it into the scene"""
        if color is not None:
            mesh.visual.vertex_colors = color
            mesh.visual.face_colors = color

        mesh.metadata['extras'] = metadata
        mesh.metadata['name'] = name
        self.elements[name] = metadata
        self.scene.add_geometry(mesh, node_name=name, geom_name=name)
        return mesh

    def add_box(self, name: str, size: list, center: list, color: list = None, metadata: dict = None, rotation: tuple = None):
        """
        Adds an axis-aligned or rotated box to the scene (all dimensions in inches).
        size: [dx, dy, dz]
        center: [cx, cy, cz]
        rotation: (angle_rad, [axis_x, axis_y, axis_z]) optional
        """
        mesh = trimesh.creation.box(extents=size)
        if rotation:
            angle, axis = rotation
            mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, axis))
        mesh.apply_translation(center)
        meta = metadata or {
            "name": name,
            "type": "box",
            "dimensions": f"{size[0]}\" x {size[1]}\" x {size[2]}\"",
            "description": name
        }
        return self.add_mesh_with_metadata(name, mesh, meta, color)

    def add_roof_prism(self, name: str, width: float, length: float, height: float, center: list, color: list = None, metadata: dict = None, open_front: bool = False):
        """Triangular gable roof prism (dimensions in inches). width(X), length(Z), height(Y)"""
        w2 = width / 2.0
        l2 = length / 2.0
        v = np.array([
            [-w2, 0, -l2], [w2, 0, -l2], [0, height, -l2],
            [-w2, 0, l2],  [w2, 0, l2],  [0, height, l2]
        ], dtype=np.float64)
        if open_front:
            f = np.array([
                [0, 2, 1],             # back triangle (-Z)
                [0, 3, 5], [0, 5, 2],  # west slope (-X)
                [1, 2, 5], [1, 5, 4],  # east slope (+X)
                [0, 1, 4], [0, 4, 3]   # bottom soffit
            ], dtype=np.int64)
        else:
            f = np.array([
                [0, 2, 1], [3, 4, 5],
                [0, 3, 5], [0, 5, 2],
                [1, 2, 5], [1, 5, 4],
                [0, 1, 4], [0, 4, 3]
            ], dtype=np.int64)

        mesh = trimesh.Trimesh(vertices=v, faces=f)
        mesh.apply_translation(center)
        meta = metadata or {"name": name, "type": "roof", "description": "Gable Roof"}
        return self.add_mesh_with_metadata(name, mesh, meta, color)

    def add_asymmetric_roof_prism(self, name: str, left_eave: list, right_eave: list, ridge: list, length: float, center_z: float, color: list = None, metadata: dict = None, open_front: bool = False):
        """Constructs an asymmetric gable roof prism (e.g. Craftsman roof with extended porch eave)."""
        l2 = length / 2.0
        x_l, y_l = left_eave
        x_r, y_r = right_eave
        x_p, y_p = ridge
        v = np.array([
            [x_l, y_l, center_z - l2],
            [x_r, y_r, center_z - l2],
            [x_p, y_p, center_z - l2],
            [x_l, y_l, center_z + l2],
            [x_r, y_r, center_z + l2],
            [x_p, y_p, center_z + l2]
        ], dtype=np.float64)
        if open_front:
            f = np.array([
                [0, 2, 1],
                [0, 3, 5], [0, 5, 2],
                [1, 2, 5], [1, 5, 4],
                [0, 1, 4], [0, 4, 3]
            ], dtype=np.int64)
        else:
            f = np.array([
                [0, 2, 1], [3, 4, 5],
                [0, 3, 5], [0, 5, 2],
                [1, 2, 5], [1, 5, 4],
                [0, 1, 4], [0, 4, 3]
            ], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=v, faces=f)
        mesh.fix_normals()
        meta = metadata or {"name": name, "type": "roof", "description": "Asymmetric Gable Roof"}
        return self.add_mesh_with_metadata(name, mesh, meta, color)

    def add_gable_wall_triangle(self, name: str, width: float, height: float, center_y: float, center_z: float, color: list, center_x: float = 0.0, metadata: dict = None):
        """Triangular vertical wall pediment for gable front."""
        w2 = width / 2.0
        v = np.array([
            [-w2, 0.0, 0.0],
            [w2, 0.0, 0.0],
            [0.0, height, 0.0]
        ], dtype=np.float64)
        f = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=v, faces=f)
        mesh.apply_translation([center_x, center_y, center_z])
        meta = metadata or {"name": name, "scope": "out-of-scope", "layer": "reference", "type": "wall", "description": name}
        return self.add_mesh_with_metadata(name, mesh, meta, color)

    def add_hipped_roof(self, name: str, width: float, length: float, height: float, center: list, color: list = None, metadata: dict = None):
        """Constructs a watertight hipped roof (ridge along whichever axis is longer)."""
        w2 = width / 2.0
        l2 = length / 2.0
        if length >= width:
            ridge_half = max(0.0, l2 - w2)
            v = np.array([
                [-w2, 0, -l2], [w2, 0, -l2], [w2, 0, l2], [-w2, 0, l2],
                [0, height, -ridge_half], [0, height, ridge_half]
            ], dtype=np.float64)
            f = np.array([
                [0, 1, 4],
                [2, 3, 5],
                [1, 2, 5], [1, 5, 4],
                [3, 0, 4], [3, 4, 5],
                [0, 3, 2], [0, 2, 1]
            ], dtype=np.int64)
        else:
            ridge_half = max(0.0, w2 - l2)
            v = np.array([
                [-w2, 0, -l2], [w2, 0, -l2], [w2, 0, l2], [-w2, 0, l2],
                [-ridge_half, height, 0], [ridge_half, height, 0]
            ], dtype=np.float64)
            f = np.array([
                [0, 1, 5], [0, 5, 4],
                [3, 4, 5], [3, 5, 2],
                [0, 4, 3],
                [1, 2, 5],
                [0, 3, 2], [0, 2, 1]
            ], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=v, faces=f)
        mesh.fix_normals()
        mesh.apply_translation(center)
        meta = metadata or {"name": name, "type": "roof", "description": "Hipped Roof"}
        return self.add_mesh_with_metadata(name, mesh, meta, color)

    def add_gable_roof_x(self, name: str, width: float, length: float, height: float, center: list, color: list = None, metadata: dict = None):
        """Constructs a watertight gable roof with ridge along X-axis."""
        w2 = width / 2.0
        l2 = length / 2.0
        v = np.array([
            [-w2, 0, -l2], [w2, 0, -l2], [-w2, 0, l2], [w2, 0, l2],
            [-w2, height, 0], [w2, height, 0]
        ], dtype=np.float64)
        f = np.array([
            [0, 4, 2],
            [1, 3, 5],
            [0, 1, 5], [0, 5, 4],
            [2, 4, 5], [2, 5, 3],
            [0, 2, 3], [0, 3, 1]
        ], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=v, faces=f)
        mesh.apply_translation(center)
        meta = metadata or {"name": name, "type": "roof", "description": "Gable Roof (X-axis)"}
        return self.add_mesh_with_metadata(name, mesh, meta, color)

    def create_sample_ground_scene(self, width_in: float = 240.0, depth_in: float = 240.0):
        """
        Initializes a clean reference ground plane (`scope: "out-of-scope"`) for
        prototyping new architectural or exterior assemblies in US inches.
        """
        self.scene.geometry.clear()
        self.elements.clear()
        self.add_box(
            name="ground_plane",
            size=[width_in, 4.0, depth_in],
            center=[0.0, -2.0, 0.0],
            color=[145, 162, 130, 255],
            metadata={
                "scope": "out-of-scope",
                "layer": "reference",
                "name": "ground_plane",
                "type": "terrain",
                "description": f"Reference Ground Plane ({int(width_in)}\" x {int(depth_in)}\")",
            },
        )

    def add_fence_post(self, name: str, x: float, z: float, height_in: float = 42.0, post_lumber: str = "4x4", base_y: float = 0.0, material: str = "Pressure-Treated Pine"):
        """
        Adds a standard vertical fence post.
        x, z: ground position in inches
        height_in: height above ground in inches (e.g. 42")
        """
        w, d = LUMBER_ACTUAL.get(post_lumber, (3.5, 3.5))
        cy = base_y + height_in / 2.0

        mesh = trimesh.creation.box(extents=[w, height_in, d])
        mesh.apply_translation([x, cy, z])

        meta = {
            "scope": "in-scope",
            "name": name,
            "type": "fence_post",
            "layer": "structure",
            "lumber_size": post_lumber,
            "length": f"{int(height_in)}\"",
            "material": material,
            "description": f"{post_lumber} Fence Post ({int(height_in)}\" height, {material})"
        }
        return self.add_mesh_with_metadata(name, mesh, meta, color=[145, 95, 60, 255])

    def add_post_assembly(
        self,
        name_prefix: str,
        x: float,
        z: float,
        height_in: float = 42.0,
        post_lumber: str = "4x4",
        base_y: float = 0.0,
        anchor_target: str = "ground_lawn",
        with_cap: bool = True,
        with_anchor: bool = True
    ):
        """
        Creates a complete grouped post assembly:
        - 4x4 Lumber Post (Structure layer)
        - Galvanized Ground Anchor (Hardware layer) connecting post to anchor target
        - Post Cap (Infill layer)
        - Cap Screws (Hardware layer) connecting cap to post
        """
        assembly_name = f"{name_prefix}_assembly"
        post_name = f"{name_prefix}_post"
        cap_name = f"{name_prefix}_cap"
        cap_fastener_name = f"{name_prefix}_cap_screws"
        anchor_name = f"{name_prefix}_base_anchor"

        # 1. Main Post
        w, d = LUMBER_ACTUAL.get(post_lumber, (3.5, 3.5))
        cy = base_y + height_in / 2.0
        post_mesh = trimesh.creation.box(extents=[w, height_in, d])
        post_mesh.apply_translation([x, cy, z])
        post_meta = {
            "scope": "in-scope",
            "assembly": assembly_name,
            "name": post_name,
            "type": "fence_post",
            "layer": "structure",
            "lumber_size": post_lumber,
            "length": f"{int(height_in)}\"",
            "material": "Pressure-Treated Southern Yellow Pine",
            "description": f"{post_lumber} Fence Post ({int(height_in)}\" height, PT Pine)"
        }
        self.add_mesh_with_metadata(post_name, post_mesh, post_meta, color=[145, 95, 60, 255])

        # 2. Base Anchor
        if with_anchor:
            anchor_mesh = trimesh.creation.box(extents=[w + 0.4, 3.0, d + 0.4])
            anchor_mesh.apply_translation([x, base_y + 1.5, z])
            anchor_meta = {
                "scope": "in-scope",
                "assembly": assembly_name,
                "name": anchor_name,
                "type": "connector",
                "connector_type": "post_base",
                "hardware_spec": "Simpson Strong-Tie ABA44Z",
                "connects": [post_name, anchor_target],
                "fasteners": "8x 10d HDG Common Nails + 1/2\" Anchor Bolt",
                "layer": "hardware",
                "material": "Hot-Dip Galvanized Steel",
                "description": f"Simpson Strong-Tie ABA44Z Post Base (Secures {post_name} to {anchor_target})"
            }
            self.add_mesh_with_metadata(anchor_name, anchor_mesh, anchor_meta, color=[170, 175, 180, 255])

        # 3. Post Cap & Fasteners
        if with_cap:
            cap_w = w + 0.75
            cap_mesh = trimesh.creation.box(extents=[cap_w, 1.25, cap_w])
            cap_y = base_y + height_in + 0.625
            cap_mesh.apply_translation([x, cap_y, z])
            cap_meta = {
                "scope": "in-scope",
                "assembly": assembly_name,
                "name": cap_name,
                "type": "post_cap",
                "layer": "infill",
                "material": "Cedar / Copper Finish",
                "description": f"Pyramid Post Cap for {post_lumber} Post"
            }
            self.add_mesh_with_metadata(cap_name, cap_mesh, cap_meta, color=[185, 120, 75, 255])

            cap_fastener_mesh = trimesh.creation.box(extents=[0.5, 0.25, 0.5])
            cap_fastener_mesh.apply_translation([x, base_y + height_in + 0.1, z])
            fastener_meta = {
                "scope": "in-scope",
                "assembly": assembly_name,
                "name": cap_fastener_name,
                "type": "connector",
                "connector_type": "screw",
                "hardware_spec": "2-1/2\" Exterior Composite Trim Screws",
                "connects": [cap_name, post_name],
                "fasteners": "2x 2-1/2\" Screws",
                "layer": "hardware",
                "material": "Stainless Steel",
                "description": f"Exterior Trim Screws (Secures {cap_name} to {post_name})"
            }
            self.add_mesh_with_metadata(cap_fastener_name, cap_fastener_mesh, fastener_meta, color=[190, 195, 200, 255])

    def add_fence_rail(self, name: str, start_xz: list, end_xz: list, rail_y: float, rail_lumber: str = "2x4", orientation: str = "flat", material: str = "Pressure-Treated Pine"):
        """
        Adds a horizontal rail between two points.
        orientation: 'flat' (3.5" horizontal, 1.5" vertical) or 'on_edge' (1.5" horiz, 3.5" vert)
        """
        p1 = np.array(start_xz, dtype=np.float64)
        p2 = np.array(end_xz, dtype=np.float64)
        span = float(np.linalg.norm(p2 - p1))
        if span < 1.0:
            return None

        thick, wide = LUMBER_ACTUAL.get(rail_lumber, (1.5, 3.5))
        dy = thick if orientation == "flat" else wide
        dz = wide if orientation == "flat" else thick

        mesh = trimesh.creation.box(extents=[span, dy, dz])
        mid = (p1 + p2) / 2.0
        angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])

        if abs(angle) > 1e-4:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
        mesh.apply_translation([mid[0], rail_y, mid[1]])

        meta = {
            "scope": "in-scope",
            "name": name,
            "type": "fence_rail",
            "layer": "structure",
            "lumber_size": rail_lumber,
            "length": f"{int(round(span))}\"",
            "material": material,
            "description": f"{rail_lumber} Horizontal Rail ({int(round(span))}\" span, {material})"
        }
        return self.add_mesh_with_metadata(name, mesh, meta, color=[160, 110, 70, 255])

    def add_fence_pickets(self, prefix: str, start_xz: list, end_xz: list, height_in: float = 40.0, base_y: float = 2.0, picket_lumber: str = "1x4", spacing_in: float = 3.5, material: str = "Cedar"):
        """
        Adds evenly spaced vertical pickets between start and end.
        """
        p1 = np.array(start_xz, dtype=np.float64)
        p2 = np.array(end_xz, dtype=np.float64)
        span = float(np.linalg.norm(p2 - p1))
        if span < 2.0:
            return []

        thick, wide = LUMBER_ACTUAL.get(picket_lumber, (0.75, 3.5))
        step = wide + spacing_in
        count = max(1, int(span / step))

        pickets = []
        cy = base_y + height_in / 2.0

        for i in range(count):
            t = (i + 0.5) / float(count)
            pos = (1 - t) * p1 + t * p2
            name = f"{prefix}_picket_{i+1}"

            mesh = trimesh.creation.box(extents=[wide, height_in, thick])
            angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
            if abs(angle) > 1e-4:
                mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
            mesh.apply_translation([pos[0], cy, pos[1]])

            meta = {
                "scope": "in-scope",
                "name": name,
                "type": "fence_picket",
                "layer": "infill",
                "lumber_size": picket_lumber,
                "length": f"{int(height_in)}\"",
                "material": material,
                "description": f"{picket_lumber} Picket ({int(height_in)}\" height, {material})"
            }
            p = self.add_mesh_with_metadata(name, mesh, meta, color=[185, 135, 90, 255])
            pickets.append(p)

        return pickets

    def add_connector(
        self,
        name: str,
        center: list,
        connects: list = None,
        size: list = None,
        connector_type: str = "fence_bracket",
        hardware_spec: str = "Simpson Strong-Tie FB24Z",
        fasteners: str = "4x 1-1/2\" SD Connector Screws",
        material: str = "Hot-Dip Galvanized Steel",
        description: str = None,
        rotation_y: float = 0.0
    ):
        """
        Adds a structural connector or hardware bracket.
        connects: list of component names joined by this connector (e.g. ['post_1', 'rail_1'])
        """
        if size is None:
            size = [1.6, 3.5, 0.5]  # Standard 2x4 rail bracket in inches

        mesh = trimesh.creation.box(extents=size)
        if abs(rotation_y) > 1e-4:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(rotation_y, [0, 1, 0]))
        mesh.apply_translation(center)

        desc = description or f"{hardware_spec} ({connector_type}, {material})"
        meta = {
            "scope": "in-scope",
            "name": name,
            "type": "connector",
            "layer": "hardware",
            "connector_type": connector_type,
            "hardware_spec": hardware_spec,
            "connects": connects or [],
            "fasteners": fasteners,
            "material": material,
            "description": desc
        }
        return self.add_mesh_with_metadata(name, mesh, meta, color=[180, 185, 192, 255])

    def save_model(self) -> str:
        """
        Exports the scene to model.glb with embedded extras metadata on every mesh/node.
        The model file is the single source of truth.
        """
        def tree_postprocessor(tree):
            # Ensure extras are present in nodes as well as meshes
            for node in tree.get("nodes", []):
                mesh_idx = node.get("mesh")
                if mesh_idx is not None and mesh_idx < len(tree.get("meshes", [])):
                    mesh_extras = tree["meshes"][mesh_idx].get("extras", {})
                    node["extras"] = mesh_extras
            return tree

        glb_data = gltf.export_glb(self.scene, tree_postprocessor=tree_postprocessor)
        with open(self.model_path, "wb") as f:
            f.write(glb_data)

        return self.model_path

def extract_components_from_model(glb_path: str) -> list:
    """Extracts all components and their metadata directly from the glTF binary file"""
    scene = trimesh.load(glb_path, force='scene')
    components = []
    for name, geom in scene.geometry.items():
        meta = geom.metadata.get('extras', {})
        if not meta:
            meta = {
                "name": name,
                "description": name
            }
        components.append(meta)
    return components

if __name__ == "__main__":
    import sys

    out_dir = sys.argv[1] if len(sys.argv) > 1 else None
    builder = SceneBuilder(workspace_dir=out_dir)
    os.makedirs(builder.workspace_dir, exist_ok=True)
    builder.create_sample_ground_scene()
    builder.add_post_assembly("demo_post_left", x=-36.0, z=0.0, height_in=42.0, anchor_target="ground_plane")
    builder.add_post_assembly("demo_post_right", x=36.0, z=0.0, height_in=42.0, anchor_target="ground_plane")
    saved = builder.save_model()
    print(f"Saved sample model to: {saved}")
    comps = extract_components_from_model(saved)
    print(f"Components extracted ({len(comps)}):")
    for c in comps:
        print(f" - {c.get('name')}: {c.get('description')}")
