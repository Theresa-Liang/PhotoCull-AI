"""Multi-process photo scanner with incremental SQLite caching and live progress."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

from app.config import PREVIEW_MAX_EDGE, THUMB_MAX_EDGE, get_project_cache_dir
from app.database import ProjectDB, record_recent_folder
from app.grouper import cluster_and_score


def _worker_initializer() -> None:
    """Prevent OpenCV / BLAS / OpenMP thread oversubscription across spawned workers."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENCV_NUM_THREADS"] = "1"
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass


def _process_single_unit(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker function executed inside ProcessPoolExecutor."""
    from app.ai_analyzer import analyze_image, fallback_analysis_features
    from app.raw_loader import extract_exif_metadata, load_preview_image, save_thumbnail

    root_dir = Path(task["root_dir"])
    thumbs_dir = Path(task["thumbs_dir"])
    unit = task["unit"]

    primary_abs = root_dir / unit["primary_rel_path"]
    preview_abs = root_dir / unit["preview_rel_path"]
    thumb_name = hashlib.sha1(unit["unit_key"].encode("utf-8")).hexdigest()[:20] + ".jpg"
    thumb_path = thumbs_dir / thumb_name

    try:
        pil_img, orig_w, orig_h, raw_jpeg_bytes = load_preview_image(
            primary_abs, preview_abs, max_edge=PREVIEW_MAX_EDGE
        )
        exif_info = extract_exif_metadata(
            primary_abs, preview_abs, fallback_jpeg_bytes=raw_jpeg_bytes
        )
        save_thumbnail(pil_img, thumb_path, max_edge=THUMB_MAX_EDGE)
        ai = analyze_image(pil_img)
        failed = False
        err_msg = ""
    except Exception as exc:
        failed = True
        err_msg = str(exc)
        orig_w, orig_h = 0, 0
        exif_info = extract_exif_metadata(primary_abs, preview_abs)
        ai = fallback_analysis_features()

    record = {
        "unit_key": unit["unit_key"],
        "rel_dir": unit["rel_dir"],
        "stem": unit["stem"],
        "primary_rel_path": unit["primary_rel_path"],
        "preview_rel_path": unit["preview_rel_path"],
        "associated_files_json": json.dumps(unit["associated_files"], ensure_ascii=False),
        "format_label": unit["format_label"],
        "file_size": unit["file_size"],
        "mtime_ns": unit["mtime_ns"],
        "width": orig_w,
        "height": orig_h,
        "capture_ts": exif_info["capture_ts"],
        "has_exif_time": exif_info["has_exif_time"],
        "exif_json": json.dumps(exif_info["exif"], ensure_ascii=False),
        "thumb_name": thumb_name if not failed else "",
        "dhash": ai["dhash"],
        "embedding": ai["embedding"],
        "color_hist": ai["color_hist"],
        "faces_json": json.dumps(ai["faces"], ensure_ascii=False),
        "face_count": ai["face_count"],
        "primary_face_count": ai["primary_face_count"],
        "blink_status": ai["blink_status"],
        "smile_score": ai["smile_score"],
        "raw_sharpness": ai["raw_sharpness"],
        "exposure_score": ai["exposure_score"],
        "overexposed_pct": ai["overexposed_pct"],
        "underexposed_pct": ai["underexposed_pct"],
        "mean_luma": ai["mean_luma"],
    }
    return {"record": record, "failed": failed, "error": err_msg}


class ProjectManager:
    """Manages active project DB, background scan thread, and live scan status."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._root_dir: Path | None = None
        self._cache_dir: Path | None = None
        self._db: ProjectDB | None = None
        self._cancel_event = threading.Event()
        self._scan_thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",  # idle | running | completed | cancelled | error
            "phase": "就绪",
            "root_dir": "",
            "total": 0,
            "processed": 0,
            "cached": 0,
            "failed": 0,
            "speed_fps": 0.0,
            "eta_sec": 0,
            "current_file": "",
            "total_bytes": 0,
            "error": "",
            "started_at": 0.0,
        }

    def get_active_db(self) -> tuple[Path, Path, ProjectDB]:
        with self._lock:
            if self._root_dir is None or self._cache_dir is None or self._db is None:
                raise RuntimeError("尚未打开照片文件夹")
            return self._root_dir, self._cache_dir, self._db

    def open_project(self, root_dir: str | Path) -> tuple[Path, Path, ProjectDB]:
        resolved = Path(root_dir).expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"文件夹不存在: {resolved}")
        with self._lock:
            if self._root_dir == resolved and self._db is not None:
                return self._root_dir, self._cache_dir, self._db  # type: ignore[return-value]
            if self._db is not None:
                self._db.close()
            cache_dir = get_project_cache_dir(resolved)
            db = ProjectDB(cache_dir / "index.db")
            self._root_dir = resolved
            self._cache_dir = cache_dir
            self._db = db
            return resolved, cache_dir, db

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def cancel_scan(self) -> dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            if self._state["status"] == "running":
                self._state["phase"] = "正在取消..."
        return self.get_status()

    def start_scan(
        self,
        root_dir: str,
        recursive: bool = True,
        keep_per_group: int = 2,
        similarity_threshold: float = 0.78,
        time_window_sec: float = 90.0,
        mode: str = "hybrid",
        max_group_size: int = 20,
        weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._scan_thread and self._scan_thread.is_alive():
                raise RuntimeError("已有扫描任务正在运行")

            resolved, cache_dir, db = self.open_project(root_dir)
            from app.grouper import DEFAULT_WEIGHTS

            eff_weights = weights or db.get_setting("weights", DEFAULT_WEIGHTS)
            db.set_settings(
                {
                    "keep_per_group": keep_per_group,
                    "similarity_threshold": similarity_threshold,
                    "time_window_sec": time_window_sec,
                    "mode": mode,
                    "recursive": recursive,
                    "max_group_size": max_group_size,
                    "weights": eff_weights,
                }
            )
            self._cancel_event.clear()
            self._state = {
                "status": "running",
                "phase": "正在扫描文件夹与配对 RAW/JPG...",
                "root_dir": str(resolved),
                "total": 0,
                "processed": 0,
                "cached": 0,
                "failed": 0,
                "speed_fps": 0.0,
                "eta_sec": 0,
                "current_file": "",
                "total_bytes": 0,
                "error": "",
                "started_at": time.time(),
            }
            self._scan_thread = threading.Thread(
                target=self._run_scan,
                args=(
                    resolved,
                    cache_dir,
                    db,
                    recursive,
                    keep_per_group,
                    similarity_threshold,
                    time_window_sec,
                    mode,
                    max_group_size,
                    eff_weights,
                ),
                daemon=True,
            )
            self._scan_thread.start()
            return dict(self._state)

    def _update_state(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def _run_scan(
        self,
        root_dir: Path,
        cache_dir: Path,
        db: ProjectDB,
        recursive: bool,
        keep_per_group: int,
        similarity_threshold: float,
        time_window_sec: float,
        mode: str,
        max_group_size: int = 20,
        weights: dict[str, float] | None = None,
    ) -> None:
        from app.raw_loader import discover_photo_units

        thumbs_dir = cache_dir / "thumbs"
        try:
            units = discover_photo_units(root_dir, recursive=recursive)
            total_units = len(units)
            total_bytes = sum(u["file_size"] for u in units)

            if self._cancel_event.is_set():
                self._update_state(status="cancelled", phase="已取消")
                return

            existing = db.get_cached_signatures()
            active_keys = {u["unit_key"] for u in units}
            db.mark_missing_units_deleted(active_keys)

            to_process: list[dict[str, Any]] = []
            cached_meta_updates: list[dict[str, Any]] = []
            cached_count = 0

            for u in units:
                prev = existing.get(u["unit_key"])
                if (
                    prev is not None
                    and prev["status"] == "active"
                    and prev["file_size"] == u["file_size"]
                    and prev["mtime_ns"] == u["mtime_ns"]
                    and prev["thumb_name"]
                    and (thumbs_dir / prev["thumb_name"]).exists()
                ):
                    cached_count += 1
                elif prev is not None and prev["status"] == "staged":
                    # Staged units live in _待删除, which discover skips; keep untouched
                    continue
                else:
                    to_process.append(u)

            if cached_meta_updates:
                db.update_cached_unit_metadata(cached_meta_updates)

            self._update_state(
                total=total_units,
                cached=cached_count,
                processed=cached_count,
                total_bytes=total_bytes,
                phase=(
                    f"AI 视觉解析中（命中缓存 {cached_count} 张，待解析 {len(to_process)} 张）"
                    if to_process
                    else "全部命中缓存，正在智能聚类..."
                ),
            )

            if to_process:
                max_workers = max(2, min(os.cpu_count() or 8, 12))
                if len(to_process) < max_workers:
                    max_workers = max(1, len(to_process))

                t_ai_start = time.time()
                done_new = 0
                failed_count = 0
                pending_batch: list[dict[str, Any]] = []

                with ProcessPoolExecutor(
                    max_workers=max_workers,
                    initializer=_worker_initializer,
                ) as pool:
                    task_iter = (
                        {
                            "root_dir": str(root_dir),
                            "thumbs_dir": str(thumbs_dir),
                            "unit": u,
                        }
                        for u in to_process
                    )
                    in_flight: dict[Any, str] = {}
                    # Bounded submission window avoids huge memory spikes on 10k+ photos
                    window = max_workers * 3

                    def _submit_more() -> None:
                        while len(in_flight) < window and not self._cancel_event.is_set():
                            try:
                                nxt = next(task_iter)
                            except StopIteration:
                                break
                            fut = pool.submit(_process_single_unit, nxt)
                            in_flight[fut] = nxt["unit"]["primary_rel_path"]

                    _submit_more()
                    while in_flight:
                        if self._cancel_event.is_set():
                            for fut in list(in_flight.keys()):
                                fut.cancel()
                            break

                        done_futs, _ = wait(
                            in_flight.keys(), timeout=0.4, return_when=FIRST_COMPLETED
                        )
                        for fut in done_futs:
                            rel_path = in_flight.pop(fut)
                            try:
                                res = fut.result()
                                pending_batch.append(res["record"])
                                if res["failed"]:
                                    failed_count += 1
                            except Exception:
                                failed_count += 1

                            done_new += 1
                            elapsed = max(0.05, time.time() - t_ai_start)
                            fps = done_new / elapsed
                            remaining = len(to_process) - done_new
                            eta = int(remaining / fps) if fps > 0.01 else 0

                            if len(pending_batch) >= 50:
                                db.upsert_analyzed_batch(pending_batch)
                                pending_batch.clear()

                            self._update_state(
                                processed=cached_count + done_new,
                                failed=failed_count,
                                speed_fps=round(fps, 1),
                                eta_sec=eta,
                                current_file=rel_path,
                            )

                        _submit_more()

                    if pending_batch:
                        db.upsert_analyzed_batch(pending_batch)
                        pending_batch.clear()

                if self._cancel_event.is_set():
                    # Still cluster whatever we processed so far
                    self._update_state(phase="正在保存已解析结果...")
                    photos = db.get_active_photos_for_clustering()
                    if photos:
                        updates, groups = cluster_and_score(
                            photos,
                            keep_per_group=keep_per_group,
                            similarity_threshold=similarity_threshold,
                            time_window_sec=time_window_sec,
                            mode=mode,
                            respect_locks=True,
                            max_group_size=max_group_size,
                            weights=weights,
                        )
                        db.save_clustering_results(updates, groups)
                    self._update_state(status="cancelled", phase="已取消（已保存部分进度）")
                    return

            self._update_state(phase="正在进行相似聚类与 AI 最佳评分...")
            photos = db.get_active_photos_for_clustering()
            updates, groups = cluster_and_score(
                photos,
                keep_per_group=keep_per_group,
                similarity_threshold=similarity_threshold,
                time_window_sec=time_window_sec,
                mode=mode,
                respect_locks=True,
                max_group_size=max_group_size,
                weights=weights,
            )
            db.save_clustering_results(updates, groups)
            summary = db.get_project_summary()
            record_recent_folder(str(root_dir), summary)

            self._update_state(
                status="completed",
                phase="分析完成",
                processed=total_units,
                eta_sec=0,
                current_file="",
            )
        except Exception as exc:
            self._update_state(
                status="error",
                phase="扫描出错",
                error=str(exc),
            )


PROJECT_MANAGER = ProjectManager()
