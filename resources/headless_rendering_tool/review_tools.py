#!/usr/bin/env python3
"""
Fast Review & Validation Helper CLI for the 3D Modelling Skill.

Subcommands:
  validate <model.glb> [--contact 0.25] [--clip 0.05] [--bounds p1,p2]
      Run BOTH metadata/connectivity validation and FCL clipping validation in a
      SINGLE Python process (single GLB load!), plus optional component bounds readout.

  comments list [--server http://127.0.0.1:8000] [--file path]
      Fetch and print a compact summary of open 3D viewer comments (IDs, text,
      target components, 3D hit bounds, camera pose, and crop/context snapshot paths).

  comments clear [id1 id2 ...] [--server http://127.0.0.1:8000]
      Clear processed comments (specific IDs or all) via the viewer server API.

  verify-comment <model.glb> <comment_id> <out.jpg> [--server http://127.0.0.1:8000]
      Render a fast (~2.5s) verification snapshot from the exact saved camera pose
      of a viewer comment so joint/geometry fixes can be visually verified immediately.

  bom <model.glb> [--stocks 8,12] [--kerf 0.25]
      On-demand lumber Bill of Materials & 1D cut-list optimizer for yard stock lengths.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.request
from collections import defaultdict

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOL_DIR not in sys.path:
    sys.path.insert(0, TOOL_DIR)


# ---------------------------------------------------------------------------
# 1. Single-Process Combined Validator (Metadata + Connectivity + Clipping)
# ---------------------------------------------------------------------------
def cmd_validate(args) -> int:
    import time
    import numpy as np
    import trimesh
    from trimesh.collision import CollisionManager
    import metadata_checker

    t0 = time.perf_counter()
    if not os.path.exists(args.model):
        print(f"ERROR: File not found: {args.model}", file=sys.stderr)
        return 1

    scene = trimesh.load(args.model, force="scene")
    geometries = scene.geometry
    all_names = set(geometries.keys())

    # Cache world-space meshes once for both contact and clipping checks
    world_meshes = {}
    for name in geometries:
        wm = metadata_checker.get_world_mesh(scene, name)
        if wm is not None and len(wm.faces) > 0:
            world_meshes[name] = wm

    # --- Pass A: Metadata, Connectivity & Physical Contact (exact metadata_checker parity) ---
    errors = []
    in_scope_names = set()
    in_scope_non_connectors = []
    connected_targets = set()
    out_of_scope_count = 0

    for name, geom in geometries.items():
        meta = geom.metadata.get("extras", {})
        if metadata_checker.is_in_scope(name, meta):
            in_scope_names.add(name)
            if meta.get("type") == "connector":
                for target in meta.get("connects", []):
                    connected_targets.add(target)
            else:
                in_scope_non_connectors.append(name)
            for err in metadata_checker.validate_component_metadata(name, meta, all_component_names=all_names):
                errors.append(f"[{name}] {err}")
        else:
            out_of_scope_count += 1

    for name in in_scope_non_connectors:
        if name not in connected_targets:
            errors.append(f"[{name}] Disconnected component: not referenced in any connector 'connects'.")

    for name, geom in geometries.items():
        meta = geom.metadata.get("extras", {})
        connects = meta.get("connects")
        if meta.get("type") == "connector" or (isinstance(connects, (list, tuple)) and len(connects) > 0):
            mesh_conn = world_meshes.get(name)
            if mesh_conn is None:
                continue
            for target in connects:
                mesh_target = world_meshes.get(target)
                if mesh_target is None:
                    continue
                is_touching, dist = metadata_checker.check_components_touching(
                    mesh_conn, mesh_target, tolerance_inches=args.contact
                )
                if not is_touching:
                    errors.append(
                        f"[{name}] Physical contact failure with '{target}': "
                        f"distance {dist:.2f}\" > tolerance {args.contact}\""
                    )

    # --- Pass B: Pairwise Clipping / Penetration Check (exact clipping_checker parity) ---
    cm = CollisionManager()
    for name, wm in world_meshes.items():
        cm.add_object(name, wm)

    clip_issues = []
    is_colliding, pairs = cm.in_collision_internal(return_names=True)
    if is_colliding:
        for name_a, name_b in pairs:
            if "ground" in name_a.lower() or "ground" in name_b.lower():
                continue
            meta_a = geometries[name_a].metadata.get("extras", {})
            meta_b = geometries[name_b].metadata.get("extras", {})
            if meta_a.get("scope") == "out-of-scope" and meta_b.get("scope") == "out-of-scope":
                continue
            ba, bb = world_meshes[name_a].bounds, world_meshes[name_b].bounds
            overlap_dim = np.minimum(ba[1], bb[1]) - np.maximum(ba[0], bb[0])
            if np.all(overlap_dim > args.clip):
                pen = round(float(np.min(overlap_dim)), 2)
                clip_issues.append(f"'{name_a}' penetrates '{name_b}' by ~{pen}\"")

    dt = time.perf_counter() - t0
    print(
        f"Validated {os.path.basename(args.model)} in {dt:.2f}s | "
        f"Total: {len(geometries)} (In-Scope: {len(in_scope_names)}, Out-of-Scope: {out_of_scope_count})"
    )

    if args.bounds:
        prefixes = [p.strip() for p in args.bounds.split(",") if p.strip()]
        for name in sorted(world_meshes.keys()):
            if any(name.startswith(p) or p in name for p in prefixes):
                b = world_meshes[name].bounds
                print(
                    f"  BOUNDS {name:<32s} "
                    f"X=[{b[0][0]:7.2f},{b[1][0]:7.2f}] "
                    f"Y=[{b[0][1]:6.2f},{b[1][1]:6.2f}] "
                    f"Z=[{b[0][2]:7.2f},{b[1][2]:7.2f}]"
                )

    if errors:
        print(f"FAIL Metadata/Connectivity ({len(errors)} issue(s)):")
        for e in errors:
            print(f"  - {e}")
    else:
        print(f"PASS Metadata/Connectivity (tolerance {args.contact}\")")

    if clip_issues:
        print(f"FAIL Clipping ({len(clip_issues)} issue(s) > {args.clip}\"):")
        for c in clip_issues:
            print(f"  - {c}")
    else:
        print(f"PASS Clipping (tolerance {args.clip}\")")

    return 0 if (not errors and not clip_issues) else 2


# ---------------------------------------------------------------------------
# 2. Comments Inspection, Clearing & Camera-Matched Verification Snapshot
# ---------------------------------------------------------------------------
def _fetch_comments(server: str, file_path: str = None) -> list:
    if file_path and os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else data.get("open_comments", [])
    with urllib.request.urlopen(f"{server.rstrip('/')}/api/comments", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("open_comments", [])


def cmd_comments_list(args) -> int:
    comments = _fetch_comments(args.server, args.file)
    if not comments:
        print("No open comments.")
        return 0
    print(f"Open Comments ({len(comments)}):")
    for idx, c in enumerate(comments, 1):
        print(f"\n[{idx}] {c.get('id')} ({c.get('kind', 'components')})")
        print(f"  Text:       {c.get('text')}")
        if c.get("components"):
            print(f"  Components: {', '.join(c['components'])}")
        if c.get("camera"):
            cam = c["camera"]
            print(f"  Camera:     pos={cam.get('position')} tgt={cam.get('target')} fov={cam.get('fov')}")
        if c.get("region") and c["region"].get("hit_bbox_3d"):
            bb = c["region"]["hit_bbox_3d"]
            print(f"  Hit BBox:   min={bb.get('min')} max={bb.get('max')}")
        if c.get("crop_image_path"):
            print(f"  Crop Img:   {c['crop_image_path']}")
        if c.get("context_image_path"):
            print(f"  Ctx Img:    {c['context_image_path']}")
    return 0


def cmd_comments_clear(args) -> int:
    url = f"{args.server.rstrip('/')}/api/comments/clear"
    payload = {"ids": args.ids} if args.ids else {}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    print(f"Cleared {len(res.get('removed_ids', []))} comment(s): {res.get('removed_ids', [])}")
    return 0


def cmd_verify_comment(args) -> int:
    from PIL import Image
    import renderer

    comments = _fetch_comments(args.server, args.file)
    target = next((c for c in comments if c.get("id") == args.comment_id), None)
    if target is None:
        print(f"ERROR: Comment '{args.comment_id}' not found.", file=sys.stderr)
        return 1
    cam = target.get("camera")
    if not cam or not cam.get("position") or not cam.get("target"):
        print(f"ERROR: Comment '{args.comment_id}' has no saved camera parameters.", file=sys.stderr)
        return 1

    geoms = renderer.extract_world_geometries(args.model)
    ps = renderer.prepare_raycast_scene(geoms)
    with tempfile.TemporaryDirectory() as td:
        tmp_png = os.path.join(td, "verify.png")
        renderer.render_geometries_to_image(
            None,
            tmp_png,
            resolution=(900, 630),
            camera_pos=cam["position"],
            camera_target=cam["target"],
            fov_deg=float(cam.get("fov", 50.0)),
            ssaa=1,
            edge_lines=True,
            seam_lines=True,
            crease_darken=0.81,
            seam_darken=0.56,
            cast_shadows=True,
            shadow_samples=2,
            ao_samples=4,
            ao_radius=14.0,
            ao_strength=0.56,
            prebuilt_scene=ps,
        )
        im = Image.open(tmp_png).convert("RGB")
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        if args.out.lower().endswith((".jpg", ".jpeg")):
            im.save(args.out, format="JPEG", quality=90, optimize=True)
        else:
            im.save(args.out, format="PNG")
    print(f"Saved verification snapshot: {args.out}")
    return 0


# ---------------------------------------------------------------------------
# 3. On-Demand Lumber BOM & 1D Stock Cut-List Optimizer
# ---------------------------------------------------------------------------
def _pack_1d_stocks(piece_list: list, stock_ft_list: list, kerf: float = 0.25):
    items = sorted(piece_list, key=lambda x: -x[1])
    total_net = sum(x[1] for x in items)
    stocks_in = sorted([float(s) * 12.0 for s in stock_ft_list])
    if len(stocks_in) == 1:
        # Simple Best-Fit-Decreasing for single stock length
        bins = []
        for pname, plen in items:
            chosen = None
            for b in bins:
                need = plen if not b["pieces"] else plen + kerf
                if b["rem"] >= need and (chosen is None or b["rem"] < chosen["rem"]):
                    chosen = b
            if chosen is None:
                chosen = {"cap": stocks_in[0], "rem": stocks_in[0], "pieces": []}
                bins.append(chosen)
            need = plen if not chosen["pieces"] else plen + kerf
            chosen["rem"] -= need
            chosen["pieces"].append((pname, plen))
        tot_lf = sum(b["cap"] for b in bins) / 12.0
        counts = {int(stocks_in[0] // 12): len(bins)}
        return tot_lf, counts, bins, total_net

    # Exact minimum-waste search across 2 yard stock lengths (e.g. 8' and 12')
    s_small, s_large = stocks_in[0], stocks_in[-1]
    max_large = min(len(items), int(total_net // (s_small * 0.8)) + 6)
    best = None
    for n_lg in range(max_large + 1):
        for n_sm in range(max_large * 2 + 2):
            tot_in = n_lg * s_large + n_sm * s_small
            if tot_in < total_net:
                continue
            tot_lf = tot_in / 12.0
            if best is not None and tot_lf > best[0]:
                break
            for caps in ([s_large] * n_lg + [s_small] * n_sm, [s_small] * n_sm + [s_large] * n_lg):
                bins = [{"cap": c, "rem": c, "pieces": []} for c in caps]
                ok = True
                for pname, plen in items:
                    chosen = None
                    for b in bins:
                        need = plen if not b["pieces"] else plen + kerf
                        if b["rem"] >= need and (chosen is None or b["rem"] < chosen["rem"]):
                            chosen = b
                    if chosen is None:
                        ok = False
                        break
                    need = plen if not chosen["pieces"] else plen + kerf
                    chosen["rem"] -= need
                    chosen["pieces"].append((pname, plen))
                if ok:
                    cand = (tot_lf, n_lg + n_sm, {int(s_small // 12): n_sm, int(s_large // 12): n_lg}, bins)
                    if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                        best = cand
                    break
    return best[0], best[2], best[3], total_net


def cmd_bom(args) -> int:
    import trimesh

    scene = trimesh.load(args.model, force="scene")
    stock_fts = [int(x.strip()) for x in args.stocks.split(",") if x.strip()]
    cuts = defaultdict(list)
    hw_counts = defaultdict(int)
    composites = []

    for name, geom in sorted(scene.geometry.items()):
        ex = geom.metadata.get("extras", {})
        if ex.get("scope") != "in-scope":
            continue
        ctype = ex.get("type")
        if ctype == "connector":
            hw_counts[(ex.get("connector_type", ""), ex.get("hardware_spec", ""), ex.get("fasteners", ""))] += 1
            continue
        if ctype == "gate" or "grid" in str(ex.get("description", "")).lower():
            composites.append((name, ex.get("description", "")))
            continue
        lsize = ex.get("lumber_size", "other")
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(ex.get("length", "0")))
        length_in = float(m.group(1)) if m else 0.0
        if length_in > 0:
            cuts[lsize].append((name, length_in))

    print(f"=== LUMBER BOM ({os.path.basename(args.model)}, stocks={stock_fts} ft, kerf={args.kerf}\") ===")
    for lsize in sorted(cuts.keys()):
        plist = cuts[lsize]
        if max(p[1] for p in plist) > max(stock_fts) * 12.0 or "cap" in lsize.lower():
            print(f"  {lsize}: {len(plist)}x unit(s)")
            continue
        tot_lf, counts, bins, net_in = _pack_1d_stocks(plist, stock_fts, kerf=args.kerf)
        waste_pct = 100.0 * (tot_lf * 12.0 - net_in) / max(tot_lf * 12.0, 1e-6)
        buy_str = " + ".join(f"{cnt}x {ft}ft" for ft, cnt in sorted(counts.items()) if cnt > 0)
        print(f"  {lsize:<6s} | BUY: {buy_str:<18s} | {len(plist):2d} cuts | net={net_in/12:5.1f} LF | stock={tot_lf:5.1f} LF | waste={waste_pct:4.1f}%")

    if composites:
        print("\nComposite Assemblies (break down from project designer if needed):")
        for cname, cdesc in composites:
            print(f"  - {cname}: {cdesc}")

    print("\nHardware & Connectors:")
    for (ct, spec, fast), cnt in sorted(hw_counts.items()):
        print(f"  {cnt:2d}x [{ct}] {spec} | {fast}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Fast 3D Modelling Review & Validation Tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Single-load metadata + connectivity + clipping check")
    p_val.add_argument("model", help="Path to model.glb")
    p_val.add_argument("--contact", type=float, default=0.25)
    p_val.add_argument("--clip", type=float, default=0.05)
    p_val.add_argument("--bounds", default="", help="Comma-separated name prefixes/substrings to print XYZ bounds")
    p_val.set_defaults(func=cmd_validate)

    p_cmt = sub.add_parser("comments", help="Inspect or clear open 3D viewer comments")
    cmt_sub = p_cmt.add_subparsers(dest="cmt_cmd", required=True)
    p_cl = cmt_sub.add_parser("list", help="List open viewer comments")
    p_cl.add_argument("--server", default="http://127.0.0.1:8000")
    p_cl.add_argument("--file", default=None)
    p_cl.set_defaults(func=cmd_comments_list)
    p_cc = cmt_sub.add_parser("clear", help="Clear open viewer comments")
    p_cc.add_argument("ids", nargs="*", help="Specific comment IDs to clear (omit to clear all)")
    p_cc.add_argument("--server", default="http://127.0.0.1:8000")
    p_cc.set_defaults(func=cmd_comments_clear)

    p_ver = sub.add_parser("verify-comment", help="Render fast snapshot from a comment's exact camera pose")
    p_ver.add_argument("model", help="Path to model.glb")
    p_ver.add_argument("comment_id", help="Comment ID (e.g. cmt_12345678)")
    p_ver.add_argument("out", help="Output JPEG/PNG path")
    p_ver.add_argument("--server", default="http://127.0.0.1:8000")
    p_ver.add_argument("--file", default=None)
    p_ver.set_defaults(func=cmd_verify_comment)

    p_bom = sub.add_parser("bom", help="On-demand lumber BOM & stock cut-list optimizer")
    p_bom.add_argument("model", help="Path to model.glb")
    p_bom.add_argument("--stocks", default="8,12", help="Comma-separated available lumber lengths in feet")
    p_bom.add_argument("--kerf", type=float, default=0.25, help="Saw kerf/trim allowance in inches")
    p_bom.set_defaults(func=cmd_bom)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
