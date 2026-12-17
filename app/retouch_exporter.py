"""Multi-process batch exporter for AI-retouched finished photos (_AI精修成片)."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

from app.config import EXPORT_DIR_NAME
from app.database import ProjectDB
from app.scanner import _worker_initializer


def _export_single_photo(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for exporting a single retouched photo."""
    from app.raw_loader import load_export_image
    from app.retouch_engine import apply_retouch

    root_dir = Path(task["root_dir"])
    out_root = Path(task["output_dir"])
    photo = task["photo"]
    recipe = task["recipe"]
    quality_mode = task["quality_mode"]

    primary_abs = root_dir / photo["primary_rel_path"]
    preview_abs = root_dir / photo["preview_rel_path"]
    rel_dir = photo.get("rel_dir", "")
    stem = photo["stem"]

    target_dir = out_root / rel_dir if rel_dir else out_root
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{stem}.jpg"

    try:
        pil_img, exif_bytes = load_export_image(
            primary_abs, preview_abs, quality_mode=quality_mode
        )
        edited_img, stats = apply_retouch(pil_img, recipe=recipe)
        save_kwargs: dict[str, Any] = {
            "format": "JPEG",
            "quality": 95,
            "subsampling": 0,
            "optimize": True,
        }
        if exif_bytes:
            save_kwargs["exif"] = exif_bytes
        edited_img.save(out_path, **save_kwargs)
        return {
            "ok": True,
            "out_path": str(out_path),
            "faces_retouched": stats.get("faces_retouched", 0),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "file": photo["primary_rel_path"]}


class RetouchExportManager:
    """Background batch export coordinator with live progress and cancellation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",  # idle | running | completed | cancelled | error
            "phase": "就绪",
            "total": 0,
            "processed": 0,
            "failed": 0,
            "speed_fps": 0.0,
            "eta_sec": 0,
            "current_file": "",
            "output_dir": "",
            "error": "",
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def cancel_export(self) -> dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            if self._state["status"] == "running":
                self._state["phase"] = "正在停止导出..."
        return self.get_status()

    def start_export(
        self,
        root_dir: Path,
        db: ProjectDB,
        default_recipe: dict[str, Any],
        quality_mode: str = "fast",
        photo_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("当前已有批量精修导出任务在运行")

            photos = db.get_kept_photos_for_export(photo_ids)
            if not photos:
                raise ValueError("没有可导出的已保留照片")

            output_dir = root_dir / EXPORT_DIR_NAME
            output_dir.mkdir(parents=True, exist_ok=True)
            self._cancel_event.clear()
            self._state = {
                "status": "running",
                "phase": "正在准备 AI 精修出图...",
                "total": len(photos),
                "processed": 0,
                "failed": 0,
                "speed_fps": 0.0,
                "eta_sec": 0,
                "current_file": "",
                "output_dir": str(output_dir),
                "error": "",
            }
            self._thread = threading.Thread(
                target=self._run_export,
                args=(root_dir, output_dir, photos, default_recipe, quality_mode),
                daemon=True,
            )
            self._thread.start()
            return dict(self._state)

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def _run_export(
        self,
        root_dir: Path,
        output_dir: Path,
        photos: list[dict[str, Any]],
        default_recipe: dict[str, Any],
        quality_mode: str,
    ) -> None:
        try:
            max_workers = max(1, min(os.cpu_count() or 6, 8, len(photos)))
            t_start = time.time()
            done_cnt = 0
            failed_cnt = 0

            with ProcessPoolExecutor(
                max_workers=max_workers, initializer=_worker_initializer
            ) as pool:
                task_iter = (
                    {
                        "root_dir": str(root_dir),
                        "output_dir": str(output_dir),
                        "photo": p,
                        "recipe": p.get("retouch") or default_recipe,
                        "quality_mode": quality_mode,
                    }
                    for p in photos
                )
                in_flight: dict[Any, str] = {}
                window = max_workers * 2

                def _submit_more() -> None:
                    while len(in_flight) < window and not self._cancel_event.is_set():
                        try:
                            nxt = next(task_iter)
                        except StopIteration:
                            break
                        fut = pool.submit(_export_single_photo, nxt)
                        in_flight[fut] = nxt["photo"]["primary_rel_path"]

                _submit_more()
                while in_flight:
                    if self._cancel_event.is_set():
                        for fut in list(in_flight.keys()):
                            fut.cancel()
                        break

                    done_futs, _ = wait(
                        in_flight.keys(), timeout=0.35, return_when=FIRST_COMPLETED
                    )
                    for fut in done_futs:
                        rel_path = in_flight.pop(fut)
                        try:
                            res = fut.result()
                            if not res.get("ok"):
                                failed_cnt += 1
                        except Exception:
                            failed_cnt += 1

                        done_cnt += 1
                        elapsed = max(0.05, time.time() - t_start)
                        fps = done_cnt / elapsed
                        eta = int((len(photos) - done_cnt) / fps) if fps > 0.01 else 0
                        self._update(
                            phase=f"AI 精修出图中 ({done_cnt}/{len(photos)})",
                            processed=done_cnt,
                            failed=failed_cnt,
                            speed_fps=round(fps, 1),
                            eta_sec=eta,
                            current_file=rel_path,
                        )
                    _submit_more()

            if self._cancel_event.is_set():
                self._update(status="cancelled", phase="已取消导出")
            else:
                self._update(
                    status="completed",
                    phase=f"导出完成：共 {done_cnt - failed_cnt} 张成片",
                    eta_sec=0,
                    current_file="",
                )
        except Exception as exc:
            self._update(status="error", phase="导出出错", error=str(exc))


RETOUCH_EXPORTER = RetouchExportManager()
