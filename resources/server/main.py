#!/usr/bin/env python3
"""
FastAPI Server for the 3D Modelling Interactive Viewer.
Serves the interactive Three.js client, streams live model updates via SSE,
synchronizes camera views, and persists component & 2D-region review comments
(with cropped + context JPEG snapshots, camera parameters, and 3D hit geometry).
"""

import argparse
import os
import json
import uuid
import base64
import asyncio
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Set, Optional, List, Dict, Any
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIENT_DIR = os.path.join(BASE_DIR, "client")


def _env(primary: str, legacy: str = None, default: str = "") -> str:
    val = os.environ.get(primary)
    if val is not None and val.strip():
        return val.strip()
    if legacy:
        lval = os.environ.get(legacy)
        if lval is not None and lval.strip():
            return lval.strip()
    return default


def _resolve_workspace_dir(active_project: str, explicit_dir: str, explicit_model: str) -> str:
    if explicit_dir:
        return os.path.abspath(explicit_dir)
    if explicit_model:
        return os.path.dirname(os.path.abspath(explicit_model))

    # 1. Prefer current working directory (works across any skill installation path / agent harness)
    cwd = os.getcwd()
    for cand in (
        os.path.join(cwd, "projects", active_project),
        os.path.join(cwd, active_project),
    ):
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    if os.path.exists(os.path.join(cwd, "model.glb")):
        return os.path.abspath(cwd)

    # 2. Fallback: walk upward from this script to locate a repo-local projects/<project>
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        cand = os.path.join(cur, "projects", active_project)
        if os.path.isdir(cand):
            return os.path.abspath(cand)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    return os.path.join(BASE_DIR, "workspace")


ACTIVE_PROJECT = ""
EXPLICIT_MODEL_PATH = ""
WORKSPACE_DIR = ""
SCRATCH_DIR = ""
CAMERA_PATH = ""
OPEN_COMMENTS_PATH = ""
SNAPSHOTS_DIR = ""


def configure_runtime(
    project: Optional[str] = None,
    project_dir: Optional[str] = None,
    model_path: Optional[str] = None,
    state_dir: Optional[str] = None,
) -> None:
    global ACTIVE_PROJECT, EXPLICIT_MODEL_PATH, WORKSPACE_DIR
    global SCRATCH_DIR, CAMERA_PATH, OPEN_COMMENTS_PATH, SNAPSHOTS_DIR

    EXPLICIT_MODEL_PATH = (model_path or _env("MODEL3D_MODEL_PATH", "AGY_3D_MODEL_PATH")).strip()
    explicit_dir = (project_dir or _env("MODEL3D_PROJECT_DIR", "AGY_3D_PROJECT_DIR")).strip()
    ACTIVE_PROJECT = (project or _env("MODEL3D_PROJECT", "AGY_3D_PROJECT", "")).strip()
    if not ACTIVE_PROJECT:
        if EXPLICIT_MODEL_PATH:
            ACTIVE_PROJECT = os.path.basename(os.path.dirname(os.path.abspath(EXPLICIT_MODEL_PATH))) or "default"
        elif explicit_dir:
            ACTIVE_PROJECT = os.path.basename(os.path.abspath(explicit_dir)) or "default"
        else:
            ACTIVE_PROJECT = "default"

    WORKSPACE_DIR = _resolve_workspace_dir(ACTIVE_PROJECT, explicit_dir, EXPLICIT_MODEL_PATH)
    SCRATCH_DIR = (
        state_dir
        or _env("MODEL3D_STATE_DIR", "AGY_SCRATCH_DIR")
        or os.path.join(tempfile.gettempdir(), "3d_modelling_viewer", ACTIVE_PROJECT)
    )
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    CAMERA_PATH = os.path.join(SCRATCH_DIR, "camera.json")
    OPEN_COMMENTS_PATH = os.path.join(SCRATCH_DIR, "open_comments.json")
    SNAPSHOTS_DIR = os.path.join(SCRATCH_DIR, "comment_snapshots")
    os.makedirs(SNAPSHOTS_DIR, exist_ok=True)


configure_runtime()


def get_active_model_path() -> str:
    if EXPLICIT_MODEL_PATH:
        return os.path.abspath(EXPLICIT_MODEL_PATH)
    p = os.path.join(WORKSPACE_DIR, "model.glb")
    if os.path.exists(p):
        return p
    p_fallback = os.path.join(WORKSPACE_DIR, "current_model.glb")
    if os.path.exists(p_fallback):
        return p_fallback
    return p


@asynccontextmanager
async def lifespan(_app: FastAPI):
    watcher = asyncio.create_task(watch_model_file())
    try:
        yield
    finally:
        watcher.cancel()


app = FastAPI(title="3D Model Viewer", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

connected_queues: Set[asyncio.Queue] = set()


class CameraPayload(BaseModel):
    position: list
    target: list
    fov: float = 50.0


class CommentCreatePayload(BaseModel):
    kind: str = "components"  # "components" | "region"
    components: List[str] = []
    text: str
    camera: Optional[Dict[str, Any]] = None
    region: Optional[Dict[str, Any]] = None
    detected_components: Optional[List[Dict[str, Any]]] = None
    crop_image_b64: Optional[str] = None
    context_image_b64: Optional[str] = None


class CommentUpdatePayload(BaseModel):
    text: str
    components: Optional[List[str]] = None


class CommentClearPayload(BaseModel):
    ids: Optional[List[str]] = None


def _save_data_url_jpeg(data_url: Optional[str], out_path: str) -> Optional[str]:
    if not data_url or not isinstance(data_url, str):
        return None
    try:
        payload = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw = base64.b64decode(payload)
        with open(out_path, "wb") as f:
            f.write(raw)
        return out_path
    except Exception:
        return None


def _load_open_comments() -> list:
    if os.path.exists(OPEN_COMMENTS_PATH):
        try:
            with open(OPEN_COMMENTS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception:
            pass
    return []


def _save_open_comments(comments: list):
    with open(OPEN_COMMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(comments, f, indent=2)


async def _broadcast_event(payload: dict):
    msg = json.dumps(payload)
    for q in list(connected_queues):
        await q.put(msg)


@app.get("/api/model.glb")
async def get_model():
    model_path = get_active_model_path()
    if not os.path.exists(model_path):
        return JSONResponse({"error": "Model not yet generated"}, status_code=404)
    return FileResponse(
        model_path,
        media_type="model/gltf-binary",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/config")
async def get_viewer_config():
    """Return optional per-project viewer configuration (spawn pose, walk mode, interior lights)."""
    cfg_path = os.path.join(WORKSPACE_DIR, "viewer_config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


@app.get("/api/status")
async def get_status():
    comps_count = 0
    model_path = get_active_model_path()
    if os.path.exists(model_path):
        try:
            import trimesh
            scene = trimesh.load(model_path, force="scene")
            comps_count = len(scene.geometry)
        except Exception:
            pass
    return {
        "project": ACTIVE_PROJECT,
        "model_file": os.path.basename(model_path),
        "components_count": comps_count,
    }


@app.post("/api/camera")
async def update_camera(payload: CameraPayload):
    try:
        with open(CAMERA_PATH, "w", encoding="utf-8") as f:
            json.dump(payload.model_dump(), f, indent=2)
        return {"status": "ok"}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/notify_update")
async def notify_update():
    """Trigger SSE update event to all connected clients."""
    await _broadcast_event({"event": "model_updated"})
    return {"notified_clients": len(connected_queues)}


@app.get("/api/events")
async def sse_events(request: Request):
    queue = asyncio.Queue()
    connected_queues.add(queue)

    async def event_generator():
        try:
            yield f"data: {json.dumps({'event': 'connected'})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {data}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            connected_queues.discard(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Component & 2D-Region Comments Endpoints ---

@app.get("/api/comments")
async def get_comments():
    return {
        "open_comments": _load_open_comments(),
        "comments_file": OPEN_COMMENTS_PATH,
    }


@app.post("/api/comments")
async def create_comment(payload: CommentCreatePayload):
    text = payload.text.strip()
    comps = [c.strip() for c in payload.components if c and c.strip()]
    kind = "region" if payload.kind == "region" else "components"
    if not text:
        return JSONResponse({"error": "Comment text cannot be empty"}, status_code=400)
    if kind == "components" and not comps:
        return JSONResponse({"error": "At least one component must be selected"}, status_code=400)

    cid = f"cmt_{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()

    crop_fname = f"{cid}_crop.jpg"
    ctx_fname = f"{cid}_context.jpg"
    crop_path = _save_data_url_jpeg(payload.crop_image_b64, os.path.join(SNAPSHOTS_DIR, crop_fname))
    ctx_path = _save_data_url_jpeg(payload.context_image_b64, os.path.join(SNAPSHOTS_DIR, ctx_fname))

    comment: Dict[str, Any] = {
        "id": cid,
        "kind": kind,
        "project": ACTIVE_PROJECT,
        "components": comps,
        "text": text,
        "created_at": now,
        "updated_at": now,
    }
    if payload.camera is not None:
        comment["camera"] = payload.camera
    if payload.region is not None:
        comment["region"] = payload.region
    if payload.detected_components is not None:
        comment["detected_components"] = payload.detected_components
    if crop_path:
        comment["crop_image_path"] = crop_path
        comment["crop_image_url"] = f"/api/comment_snapshots/{crop_fname}"
    if ctx_path:
        comment["context_image_path"] = ctx_path
        comment["context_image_url"] = f"/api/comment_snapshots/{ctx_fname}"

    comments = _load_open_comments()
    comments.append(comment)
    _save_open_comments(comments)
    await _broadcast_event({"event": "comments_updated", "action": "created"})
    return {"status": "ok", "comment": comment, "open_comments": comments}


@app.put("/api/comments/{comment_id}")
async def update_comment(comment_id: str, payload: CommentUpdatePayload):
    text = payload.text.strip()
    if not text:
        return JSONResponse({"error": "Comment text cannot be empty"}, status_code=400)
    comments = _load_open_comments()
    for c in comments:
        if c["id"] == comment_id:
            c["text"] = text
            if payload.components is not None:
                c["components"] = [x.strip() for x in payload.components if x and x.strip()]
            c["updated_at"] = datetime.now(timezone.utc).isoformat()
            _save_open_comments(comments)
            await _broadcast_event({"event": "comments_updated", "action": "edited"})
            return {"status": "ok", "comment": c, "open_comments": comments}
    return JSONResponse({"error": f"Comment {comment_id} not found"}, status_code=404)


@app.delete("/api/comments/{comment_id}")
async def delete_comment(comment_id: str):
    comments = _load_open_comments()
    target = next((c for c in comments if c["id"] == comment_id), None)
    if target is None:
        return JSONResponse({"error": f"Comment {comment_id} not found"}, status_code=404)
    for key in ("crop_image_path", "context_image_path"):
        fpath = target.get(key)
        if fpath and os.path.exists(fpath):
            try:
                os.remove(fpath)
            except Exception:
                pass
    new_comments = [c for c in comments if c["id"] != comment_id]
    _save_open_comments(new_comments)
    await _broadcast_event({"event": "comments_updated", "action": "deleted"})
    return {"status": "ok", "deleted_id": comment_id, "open_comments": new_comments}


@app.post("/api/comments/clear")
async def clear_comments(payload: Optional[CommentClearPayload] = None):
    """Clear specific comment IDs (or all open comments if ids is omitted) and delete their snapshots."""
    comments = _load_open_comments()
    target_ids = set(payload.ids) if (payload and payload.ids) else None
    kept = []
    removed = []
    for c in comments:
        if target_ids is None or c["id"] in target_ids:
            removed.append(c["id"])
            for key in ("crop_image_path", "context_image_path"):
                fpath = c.get(key)
                if fpath and os.path.exists(fpath):
                    try:
                        os.remove(fpath)
                    except Exception:
                        pass
        else:
            kept.append(c)
    _save_open_comments(kept)
    await _broadcast_event({"event": "comments_updated", "action": "cleared"})
    return {"status": "ok", "removed_ids": removed, "open_comments": kept}


@app.get("/api/comment_snapshots/{filename}")
async def get_comment_snapshot(filename: str):
    safe_name = os.path.basename(filename)
    fpath = os.path.join(SNAPSHOTS_DIR, safe_name)
    if not os.path.exists(fpath):
        return JSONResponse({"error": "Snapshot not found"}, status_code=404)
    return FileResponse(fpath, media_type="image/jpeg")


# File Watcher background task for live SSE model reloading
last_mtime = 0.0


async def watch_model_file():
    global last_mtime
    while True:
        await asyncio.sleep(0.8)
        model_path = get_active_model_path()
        if os.path.exists(model_path):
            mtime = os.path.getmtime(model_path)
            if last_mtime > 0 and mtime > last_mtime:
                last_mtime = mtime
                await notify_update()
            else:
                last_mtime = mtime


app.mount("/", StaticFiles(directory=CLIENT_DIR, html=True), name="client")

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Interactive 3D Model Viewer Server")
    parser.add_argument("--project", default=None, help="Project name under ./projects/<name>")
    parser.add_argument("--project-dir", default=None, help="Explicit project directory containing model.glb")
    parser.add_argument("--model", default=None, help="Explicit path to a .glb model file")
    parser.add_argument("--state-dir", default=None, help="Directory for runtime camera/comment state")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    configure_runtime(
        project=args.project,
        project_dir=args.project_dir,
        model_path=args.model,
        state_dir=args.state_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port, reload=False)
