"""FastAPI server and native Edge App Mode launcher for PhotoCull AI."""

from __future__ import annotations

import argparse
import io
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from app import __version__
from app.config import DEFAULT_PORT, EXPORT_DIR_NAME, PREVIEW_MAX_EDGE, WEB_DIR, get_app_data_dir, is_frozen
from app.database import load_recent_folders, record_recent_folder
from app.file_ops import (
    export_xmp_ratings,
    get_staging_status,
    move_rejected_to_staging,
    open_in_explorer,
    purge_staging,
    restore_from_staging,
)
from app.folder_picker import pick_folder_dialog, run_picker_cli
from app.grouper import cluster_and_score, score_and_select_group
from app.raw_loader import load_preview_image, save_thumbnail
from app.retouch_engine import (
    COLOR_PRESETS,
    DEFAULT_RECIPE,
    ONE_CLICK_MODES,
    apply_retouch,
    detect_face_landmarks,
    normalize_recipe,
)
from app.retouch_exporter import RETOUCH_EXPORTER
from app.scanner import PROJECT_MANAGER

app = FastAPI(title="光影智选 · PhotoCull AI", version=__version__)

# In-memory LRU cache for high-res decoded previews (key: (photo_id, size_tag))
_PREVIEW_CACHE_LOCK = threading.Lock()
_PREVIEW_CACHE: OrderedDict[tuple[int, str], tuple[bytes, int, int]] = OrderedDict()
_PREVIEW_CACHE_MAX = 40

# In-memory LRU cache for medium-res face landmarks for instant slider preview
_LANDMARK_CACHE: OrderedDict[int, list[Any]] = OrderedDict()
_LANDMARK_CACHE_MAX = 32


def _get_cached_preview_pil(photo: dict[str, Any], size_tag: str) -> Image.Image:
    """Load and cache high-res preview PIL image for fast Lightbox, Compare, and Face Crops."""
    root_dir, _, _ = PROJECT_MANAGER.get_active_db()
    pid = int(photo["id"])
    key = (pid, size_tag)

    with _PREVIEW_CACHE_LOCK:
        hit = _PREVIEW_CACHE.get(key)
        if hit is not None:
            _PREVIEW_CACHE.move_to_end(key)
            raw_bytes, _, _ = hit
            return Image.open(io.BytesIO(raw_bytes))

    # Locate file (active or staged)
    if photo.get("status") == "staged" and photo.get("staged_files"):
        staged_map = {m["src_rel"]: m["dst_rel"] for m in photo["staged_files"]}
        prim_rel = staged_map.get(photo["primary_rel_path"], photo["primary_rel_path"])
        prev_rel = staged_map.get(photo["preview_rel_path"], photo["preview_rel_path"])
    else:
        prim_rel = photo["primary_rel_path"]
        prev_rel = photo["preview_rel_path"]

    max_edge = PREVIEW_MAX_EDGE if size_tag == "full" else 1280
    pil_img, _, _, _ = load_preview_image(
        root_dir / prim_rel,
        root_dir / prev_rel,
        max_edge=max_edge,
    )
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=88)
    jpeg_bytes = buf.getvalue()

    with _PREVIEW_CACHE_LOCK:
        _PREVIEW_CACHE[key] = (jpeg_bytes, pil_img.width, pil_img.height)
        while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
            _PREVIEW_CACHE.popitem(last=False)

    return pil_img


def _clear_preview_cache() -> None:
    with _PREVIEW_CACHE_LOCK:
        _PREVIEW_CACHE.clear()
        _LANDMARK_CACHE.clear()


# -------------------- Request Schemas --------------------


class PickFolderReq(BaseModel):
    initial_dir: str | None = None


class ScanStartReq(BaseModel):
    root_dir: str
    recursive: bool = True
    keep_per_group: int = Field(default=2, ge=1, le=20)
    similarity_threshold: float = Field(default=0.78, ge=0.45, le=0.96)
    time_window_sec: float = Field(default=90.0, ge=5.0, le=3600.0)
    mode: Literal["hybrid", "visual"] = "hybrid"
    max_group_size: int = Field(default=20, ge=0, le=500)
    weights: dict[str, float] | None = None


class DecisionReq(BaseModel):
    photo_ids: list[int]
    decision: Literal["keep", "reject"]
    lock: bool = True


class WeightReq(BaseModel):
    photo_id: int
    manual_weight: float = Field(ge=-50.0, le=50.0)
    auto_decision: bool = True


class ReviewedReq(BaseModel):
    reviewed: bool = True


class RegroupReq(BaseModel):
    keep_per_group: int = Field(default=2, ge=1, le=20)
    similarity_threshold: float = Field(default=0.78, ge=0.45, le=0.96)
    time_window_sec: float = Field(default=90.0, ge=5.0, le=3600.0)
    mode: Literal["hybrid", "visual"] = "hybrid"
    max_group_size: int = Field(default=20, ge=0, le=500)
    weights: dict[str, float] | None = None
    reset_locks: bool = False


class RestoreReq(BaseModel):
    batch_id: str | None = None
    photo_ids: list[int] | None = None


class PurgeReq(BaseModel):
    mode: Literal["recycle", "permanent"] = "recycle"


class OpenPathReq(BaseModel):
    photo_id: int | None = None


class RetouchPreviewReq(BaseModel):
    photo_id: int
    recipe: dict[str, Any] = Field(default_factory=dict)


class RetouchSaveReq(BaseModel):
    photo_id: int
    recipe: dict[str, Any] | None = None


class RetouchApplyAllReq(BaseModel):
    recipe: dict[str, Any] = Field(default_factory=dict)


class RetouchExportStartReq(BaseModel):
    recipe: dict[str, Any] = Field(default_factory=dict)
    quality_mode: Literal["fast", "raw_full"] = "fast"
    photo_ids: list[int] | None = None


# -------------------- API Endpoints --------------------


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"ok": True, "version": __version__}


@app.post("/api/pick-folder")
def api_pick_folder(req: PickFolderReq | None = None) -> dict[str, Any]:
    chosen = pick_folder_dialog(req.initial_dir if req else None)
    return {"path": chosen}


@app.get("/api/recent-folders")
def api_recent_folders() -> dict[str, Any]:
    return {"folders": load_recent_folders()}


@app.post("/api/scan/start")
def api_scan_start(req: ScanStartReq) -> dict[str, Any]:
    _clear_preview_cache()
    try:
        state = PROJECT_MANAGER.start_scan(
            root_dir=req.root_dir,
            recursive=req.recursive,
            keep_per_group=req.keep_per_group,
            similarity_threshold=req.similarity_threshold,
            time_window_sec=req.time_window_sec,
            mode=req.mode,
            max_group_size=req.max_group_size,
            weights=req.weights,
        )
        return state
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/scan/status")
def api_scan_status() -> dict[str, Any]:
    return PROJECT_MANAGER.get_status()


@app.post("/api/scan/cancel")
def api_scan_cancel() -> dict[str, Any]:
    return PROJECT_MANAGER.cancel_scan()


@app.get("/api/project/summary")
def api_project_summary() -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError:
        return {"loaded": False}
    summary = db.get_project_summary()
    summary["loaded"] = True
    summary["root_dir"] = str(root_dir)
    summary["folder_name"] = root_dir.name or str(root_dir)
    return summary


@app.get("/api/groups")
def api_list_groups(
    filter: Literal["all", "multi", "issues", "singleton", "unreviewed"] = "all",
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    groups, total = db.list_groups(filter_mode=filter, offset=offset, limit=limit)
    return {"groups": groups, "total": total, "offset": offset, "limit": limit}


@app.get("/api/groups/{group_id}")
def api_get_group(
    group_id: int,
    sort: Literal["rank", "time"] = "rank",
) -> dict[str, Any]:
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    photos = db.get_group_photos(group_id, sort_by=sort)
    if not photos:
        raise HTTPException(status_code=404, detail="未找到该分组或组内照片已移出")
    return {"group_id": group_id, "photos": photos}


@app.get("/api/photos")
def api_list_photos(
    filter: Literal["all", "keep", "reject", "blink", "blur"] = "all",
    sort: Literal["time", "score_desc", "score_asc", "size_desc"] = "time",
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=120, ge=1, le=500),
) -> dict[str, Any]:
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    photos, total = db.list_photos(
        filter_mode=filter, sort_by=sort, offset=offset, limit=limit
    )
    return {"photos": photos, "total": total, "offset": offset, "limit": limit}


@app.get("/api/photo/{photo_id}/thumb")
def api_photo_thumb(photo_id: int) -> Response:
    try:
        root_dir, cache_dir, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    photo = db.get_photo_by_id(photo_id)
    if not photo:
        raise HTTPException(status_code=404, detail="照片不存在")
    thumb_name = photo.get("thumb_name") or f"photo_{photo_id}.jpg"
    thumb_path = cache_dir / "thumbs" / thumb_name
    if not thumb_path.exists():
        try:
            pil_img = _get_cached_preview_pil(photo, "medium")
            save_thumbnail(pil_img, thumb_path)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"生成缩略图失败: {exc}")
    return FileResponse(
        path=str(thumb_path),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/photo/{photo_id}/preview")
def api_photo_preview(
    photo_id: int,
    size: Literal["full", "medium"] = "full",
) -> Response:
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    photo = db.get_photo_by_id(photo_id)
    if not photo:
        raise HTTPException(status_code=404, detail="照片不存在")
    try:
        _get_cached_preview_pil(photo, size)
        with _PREVIEW_CACHE_LOCK:
            raw_bytes = _PREVIEW_CACHE[(photo_id, size)][0]
        return Response(
            content=raw_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取预览图失败: {exc}")


@app.get("/api/photo/{photo_id}/face/{face_idx}")
def api_photo_face_crop(photo_id: int, face_idx: int) -> Response:
    """Return a crisp 260x260 1:1 zoomed face/eye crop from high-res preview."""
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    photo = db.get_photo_by_id(photo_id)
    if not photo:
        raise HTTPException(status_code=404, detail="照片不存在")
    faces = photo.get("faces", [])
    if face_idx < 0 or face_idx >= len(faces):
        raise HTTPException(status_code=404, detail="人脸索引不存在")

    try:
        pil_img = _get_cached_preview_pil(photo, "full")
        w, h = pil_img.size
        bx1, by1, bx2, by2 = faces[face_idx]["bbox"]
        cx = (bx1 + bx2) * 0.5 * w
        cy = (by1 + by2) * 0.5 * h
        bw = max(60.0, (bx2 - bx1) * w * 1.15)
        bh = max(60.0, (by2 - by1) * h * 1.15)
        side = max(bw, bh)
        x1 = max(0, int(cx - side * 0.5))
        y1 = max(0, int(cy - side * 0.5))
        x2 = min(w, int(cx + side * 0.5))
        y2 = min(h, int(cy + side * 0.5))
        crop = pil_img.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
        crop = crop.resize((260, 260), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=90)
        return Response(
            content=buf.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"裁剪人脸失败: {exc}")


@app.post("/api/photo/decision")
def api_photo_decision(req: DecisionReq) -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    affected_groups = db.set_photo_decisions(
        req.photo_ids, req.decision, lock=req.lock
    )
    summary = db.get_project_summary()
    record_recent_folder(str(root_dir), summary)
    return {"affected_groups": affected_groups, "summary": summary}


@app.post("/api/photo/weight")
def api_photo_weight(req: WeightReq) -> dict[str, Any]:
    """Adjust manual weight [-50, +50] for a photo and recompute its group's ranks/tags."""
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    clamped = max(-50.0, min(50.0, float(req.manual_weight)))
    group_id = db.set_photo_manual_weight(req.photo_id, clamped)
    if group_id is None:
        raise HTTPException(status_code=404, detail="照片不存在或已移入隔离区")

    settings = db.get_all_settings()
    keep_k = int(settings.get("keep_per_group", 2))
    weights = settings.get("weights")

    all_photos = [
        p for p in db.get_active_photos_for_clustering() if p["group_id"] == group_id
    ]
    from app.grouper import _decode_dhash, _decode_vec
    import json

    prepared = [
        {
            **p,
            "emb": _decode_vec(p.get("embedding"), 1024),
            "dhash_int": _decode_dhash(p.get("dhash", "")),
            "hist": _decode_vec(p.get("color_hist"), 48),
        }
        for p in all_photos
    ]
    ranked = score_and_select_group(
        prepared,
        keep_per_group=keep_k,
        respect_locks=True,
        weights=weights,
    )
    updates = []
    for r in ranked:
        decision = r["decision"]
        locked = r["user_locked"]
        if r["id"] == req.photo_id and req.auto_decision:
            if clamped > 0.5:
                decision = "keep"
                locked = 1
            elif clamped < -0.5:
                decision = "reject"
                locked = 1
            else:
                locked = 0
        updates.append(
            {
                "id": r["id"],
                "ai_rank": r["ai_rank"],
                "ai_score": r["ai_score"],
                "group_sharpness": r["group_sharpness"],
                "tags_json": json.dumps(r["tags"], ensure_ascii=False),
                "decision": decision,
                "user_locked": locked,
            }
        )
    db.update_group_photo_ranks(updates)
    db.recompute_group_stats([group_id])
    summary = db.get_project_summary()
    record_recent_folder(str(root_dir), summary)
    return {
        "group_id": group_id,
        "photos": db.get_group_photos(group_id, sort_by="rank"),
        "summary": summary,
    }


@app.post("/api/group/{group_id}/reviewed")
def api_group_reviewed(group_id: int, req: ReviewedReq) -> dict[str, Any]:
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    db.set_group_reviewed(group_id, req.reviewed)
    return {"ok": True, "summary": db.get_project_summary()}


@app.post("/api/group/{group_id}/auto-select")
def api_group_auto_select(group_id: int) -> dict[str, Any]:
    """Reset manual locks in this group and re-apply AI Top-K selection."""
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    settings = db.get_all_settings()
    keep_k = int(settings.get("keep_per_group", 2))
    weights = settings.get("weights")
    all_photos = [
        p for p in db.get_active_photos_for_clustering() if p["group_id"] == group_id
    ]
    if not all_photos:
        raise HTTPException(status_code=404, detail="分组不存在")

    from app.grouper import _decode_dhash, _decode_vec
    import json

    prepared = [
        {
            **p,
            "emb": _decode_vec(p.get("embedding"), 1024),
            "dhash_int": _decode_dhash(p.get("dhash", "")),
            "hist": _decode_vec(p.get("color_hist"), 48),
        }
        for p in all_photos
    ]
    ranked = score_and_select_group(
        prepared, keep_per_group=keep_k, respect_locks=False, weights=weights
    )
    db.update_group_photo_ranks(
        [
            {
                "id": r["id"],
                "ai_rank": r["ai_rank"],
                "ai_score": r["ai_score"],
                "group_sharpness": r["group_sharpness"],
                "tags_json": json.dumps(r["tags"], ensure_ascii=False),
                "decision": r["decision"],
                "user_locked": 0,
            }
            for r in ranked
        ]
    )
    db.recompute_group_stats([group_id])
    return {
        "photos": db.get_group_photos(group_id, sort_by="rank"),
        "summary": db.get_project_summary(),
    }


@app.post("/api/regroup")
def api_regroup(req: RegroupReq) -> dict[str, Any]:
    """Instantly re-cluster and re-rank all scanned photos with updated settings."""
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    from app.grouper import DEFAULT_WEIGHTS

    eff_weights = req.weights or db.get_setting("weights", DEFAULT_WEIGHTS)
    db.set_settings(
        {
            "keep_per_group": req.keep_per_group,
            "similarity_threshold": req.similarity_threshold,
            "time_window_sec": req.time_window_sec,
            "mode": req.mode,
            "max_group_size": req.max_group_size,
            "weights": eff_weights,
        }
    )
    photos = db.get_active_photos_for_clustering()
    updates, groups = cluster_and_score(
        photos,
        keep_per_group=req.keep_per_group,
        similarity_threshold=req.similarity_threshold,
        time_window_sec=req.time_window_sec,
        mode=req.mode,
        respect_locks=not req.reset_locks,
        max_group_size=req.max_group_size,
        weights=eff_weights,
    )
    db.save_clustering_results(updates, groups, preserve_reviewed=True)
    summary = db.get_project_summary()
    record_recent_folder(str(root_dir), summary)
    return {"ok": True, "summary": summary}


@app.get("/api/staging/status")
def api_staging_status() -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return get_staging_status(root_dir, db)


@app.post("/api/staging/move")
def api_staging_move() -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    result = move_rejected_to_staging(root_dir, db)
    summary = db.get_project_summary()
    record_recent_folder(str(root_dir), summary)
    return {**result, "summary": summary, "staging": get_staging_status(root_dir, db)}


@app.post("/api/staging/restore")
def api_staging_restore(req: RestoreReq | None = None) -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    result = restore_from_staging(
        root_dir,
        db,
        batch_id=req.batch_id if req else None,
        photo_ids=req.photo_ids if req else None,
    )
    summary = db.get_project_summary()
    record_recent_folder(str(root_dir), summary)
    return {**result, "summary": summary, "staging": get_staging_status(root_dir, db)}


@app.post("/api/staging/purge")
def api_staging_purge(req: PurgeReq) -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    result = purge_staging(root_dir, db, mode=req.mode)
    summary = db.get_project_summary()
    return {**result, "summary": summary, "staging": get_staging_status(root_dir, db)}


@app.post("/api/staging/open")
def api_staging_open() -> dict[str, Any]:
    try:
        root_dir, _, _ = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    open_in_explorer(root_dir / "_待删除")
    return {"ok": True}


@app.post("/api/open-photo-in-explorer")
def api_open_photo_in_explorer(req: OpenPathReq) -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if req.photo_id is not None:
        p = db.get_photo_by_id(req.photo_id)
        if p:
            open_in_explorer(root_dir / p["primary_rel_path"])
            return {"ok": True}
    open_in_explorer(root_dir)
    return {"ok": True}


@app.post("/api/export-xmp")
def api_export_xmp() -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return export_xmp_ratings(root_dir, db)


# -------------------- AI Retouch Studio Endpoints --------------------


@app.get("/api/retouch/presets")
def api_retouch_presets() -> dict[str, Any]:
    return {
        "presets": COLOR_PRESETS,
        "one_click_modes": ONE_CLICK_MODES,
        "default_recipe": DEFAULT_RECIPE,
    }


@app.post("/api/retouch/preview")
def api_retouch_preview(req: RetouchPreviewReq) -> Response:
    import numpy as np

    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    photo = db.get_photo_by_id(req.photo_id)
    if not photo:
        raise HTTPException(status_code=404, detail="照片不存在")

    try:
        pil_img = _get_cached_preview_pil(photo, "medium")
        with _PREVIEW_CACHE_LOCK:
            cached_lm = _LANDMARK_CACHE.get(req.photo_id)
            if cached_lm is not None:
                _LANDMARK_CACHE.move_to_end(req.photo_id)

        if cached_lm is None:
            rgb_arr = np.asarray(pil_img, dtype=np.uint8)
            cached_lm = detect_face_landmarks(rgb_arr)
            with _PREVIEW_CACHE_LOCK:
                _LANDMARK_CACHE[req.photo_id] = cached_lm
                while len(_LANDMARK_CACHE) > _LANDMARK_CACHE_MAX:
                    _LANDMARK_CACHE.popitem(last=False)

        edited, stats = apply_retouch(
            pil_img, recipe=req.recipe, cached_landmarks=cached_lm
        )
        buf = io.BytesIO()
        edited.save(buf, format="JPEG", quality=88)
        return Response(
            content=buf.getvalue(),
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Faces-Retouched": str(len(cached_lm)),
                "X-Applied-Faces": str(stats.get("faces_retouched", 0)),
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"后期预览生成失败: {exc}")


@app.post("/api/retouch/save")
def api_retouch_save(req: RetouchSaveReq) -> dict[str, Any]:
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    norm_recipe = normalize_recipe(req.recipe) if req.recipe else None
    ok = db.set_photo_retouch(req.photo_id, norm_recipe)
    if not ok:
        raise HTTPException(status_code=404, detail="照片不存在")
    if norm_recipe:
        db.set_settings({"retouch_recipe": norm_recipe})
    return {"ok": True, "recipe": norm_recipe}


@app.post("/api/retouch/apply-all")
def api_retouch_apply_all(req: RetouchApplyAllReq) -> dict[str, Any]:
    try:
        _, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    norm_recipe = normalize_recipe(req.recipe)
    updated = db.apply_retouch_to_kept(norm_recipe)
    db.set_settings({"retouch_recipe": norm_recipe})
    return {"ok": True, "updated_count": updated, "recipe": norm_recipe}


@app.post("/api/retouch/export/start")
def api_retouch_export_start(req: RetouchExportStartReq) -> dict[str, Any]:
    try:
        root_dir, _, db = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    norm_recipe = normalize_recipe(req.recipe)
    db.set_settings({"retouch_recipe": norm_recipe})
    try:
        return RETOUCH_EXPORTER.start_export(
            root_dir=root_dir,
            db=db,
            default_recipe=norm_recipe,
            quality_mode=req.quality_mode,
            photo_ids=req.photo_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/retouch/export/status")
def api_retouch_export_status() -> dict[str, Any]:
    return RETOUCH_EXPORTER.get_status()


@app.post("/api/retouch/export/cancel")
def api_retouch_export_cancel() -> dict[str, Any]:
    return RETOUCH_EXPORTER.cancel_export()


@app.post("/api/retouch/open-export-dir")
def api_retouch_open_export_dir() -> dict[str, Any]:
    try:
        root_dir, _, _ = PROJECT_MANAGER.get_active_db()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    open_in_explorer(root_dir / EXPORT_DIR_NAME)
    return {"ok": True}


_LAST_HEARTBEAT_TS: float = 0.0
_CLIENT_CONNECTED: bool = False


@app.post("/api/heartbeat")
def api_heartbeat() -> dict[str, Any]:
    global _LAST_HEARTBEAT_TS, _CLIENT_CONNECTED
    _LAST_HEARTBEAT_TS = time.time()
    _CLIENT_CONNECTED = True
    return {"ok": True}


@app.post("/api/shutdown")
def api_shutdown() -> dict[str, Any]:
    def _exit_soon() -> None:
        time.sleep(0.35)
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"ok": True}


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


# -------------------- Native App Launcher --------------------


def _ensure_gui_stdio() -> bool:
    """In console=False Windows .exe mode, sys.stdout/stderr are None; redirect to log."""
    redirected = False
    if sys.stdout is None or sys.stderr is None:
        log_path = get_app_data_dir() / "app.log"
        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file
        redirected = True
    return redirected


def _find_free_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 40)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_edge_or_chrome() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def _graceful_shutdown() -> None:
    status = PROJECT_MANAGER.get_status()
    if status.get("status") == "running":
        PROJECT_MANAGER.cancel_scan()
        for _ in range(15):
            if PROJECT_MANAGER.get_status().get("status") != "running":
                break
            time.sleep(0.2)
    os._exit(0)


def _launch_desktop_window(url: str) -> None:
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.2)

    browser_exe = _find_edge_or_chrome()
    profile_dir = get_app_data_dir() / "app_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)

    if browser_exe:
        try:
            t_launch = time.time()
            proc = subprocess.Popen(
                [
                    browser_exe,
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    f"--app={url}",
                    "--window-size=1480,900",
                    "--disable-features=TranslateUI",
                ]
            )
            proc.wait()
            if time.time() - t_launch >= 3.0:
                _graceful_shutdown()
                return
        except Exception:
            pass
    else:
        webbrowser.open(url)

    # Fallback / delegated-process watchdog using browser heartbeat (30 min tolerance)
    while True:
        time.sleep(5.0)
        if _CLIENT_CONNECTED:
            is_scanning = PROJECT_MANAGER.get_status().get("status") == "running"
            if not is_scanning and (time.time() - _LAST_HEARTBEAT_TS) > 1800.0:
                _graceful_shutdown()
                return


def main(default_open_app: bool = False) -> None:
    parser = argparse.ArgumentParser(description="光影智选 · PhotoCull AI")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open-app", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--folder", type=str, default="")
    parser.add_argument("--pick-folder", nargs="?", const="", default=None)
    parser.add_argument("--pick-folder-out", type=str, default="")
    args = parser.parse_args()

    if args.pick_folder is not None:
        raise SystemExit(
            run_picker_cli(args.pick_folder, args.pick_folder_out or None)
        )

    redirected = _ensure_gui_stdio()
    port = _find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"

    if args.folder and Path(args.folder).is_dir():
        PROJECT_MANAGER.open_project(args.folder)

    open_app = (default_open_app or args.open_app) and not args.no_browser
    if open_app:
        threading.Thread(
            target=_launch_desktop_window, args=(url,), daemon=True
        ).start()

    print(f"光影智选 PhotoCull AI 已启动: {url}")
    uvicorn_kwargs: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": port,
        "log_level": "warning",
    }
    if is_frozen() or redirected:
        uvicorn_kwargs["log_config"] = None
    uvicorn.run(app, **uvicorn_kwargs)


if __name__ == "__main__":
    main()
