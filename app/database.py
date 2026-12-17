"""SQLite WAL database layer for PhotoCull AI."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.config import get_recent_folders_path, normalize_folder_path


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_key TEXT UNIQUE NOT NULL,
    rel_dir TEXT NOT NULL DEFAULT '',
    stem TEXT NOT NULL,
    primary_rel_path TEXT NOT NULL,
    preview_rel_path TEXT NOT NULL,
    associated_files_json TEXT NOT NULL,
    format_label TEXT NOT NULL,
    file_size INTEGER NOT NULL DEFAULT 0,
    mtime_ns INTEGER NOT NULL DEFAULT 0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    capture_ts REAL NOT NULL DEFAULT 0,
    has_exif_time INTEGER NOT NULL DEFAULT 0,
    exif_json TEXT NOT NULL DEFAULT '{}',
    thumb_name TEXT NOT NULL DEFAULT '',
    dhash TEXT NOT NULL DEFAULT '',
    embedding BLOB,
    color_hist BLOB,
    faces_json TEXT NOT NULL DEFAULT '[]',
    face_count INTEGER NOT NULL DEFAULT 0,
    primary_face_count INTEGER NOT NULL DEFAULT 0,
    blink_status TEXT NOT NULL DEFAULT 'no_face',
    smile_score REAL NOT NULL DEFAULT 0.0,
    raw_sharpness REAL NOT NULL DEFAULT 0.0,
    exposure_score REAL NOT NULL DEFAULT 50.0,
    overexposed_pct REAL NOT NULL DEFAULT 0.0,
    underexposed_pct REAL NOT NULL DEFAULT 0.0,
    mean_luma REAL NOT NULL DEFAULT 128.0,
    group_id INTEGER NOT NULL DEFAULT 0,
    ai_rank INTEGER NOT NULL DEFAULT 1,
    ai_score REAL NOT NULL DEFAULT 0.0,
    group_sharpness REAL NOT NULL DEFAULT 0.0,
    manual_weight REAL NOT NULL DEFAULT 0.0,
    retouch_json TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    decision TEXT NOT NULL DEFAULT 'keep',
    user_locked INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    staged_files_json TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_photos_group ON photos(status, group_id, ai_rank);
CREATE INDEX IF NOT EXISTS idx_photos_decision ON photos(status, decision);
CREATE INDEX IF NOT EXISTS idx_photos_capture ON photos(status, capture_ts);

CREATE TABLE IF NOT EXISTS groups (
    group_id INTEGER PRIMARY KEY,
    photo_count INTEGER NOT NULL DEFAULT 0,
    kept_count INTEGER NOT NULL DEFAULT 0,
    rejected_count INTEGER NOT NULL DEFAULT 0,
    total_bytes INTEGER NOT NULL DEFAULT 0,
    reclaim_bytes INTEGER NOT NULL DEFAULT 0,
    start_ts REAL NOT NULL DEFAULT 0.0,
    end_ts REAL NOT NULL DEFAULT 0.0,
    has_blink_issue INTEGER NOT NULL DEFAULT 0,
    has_blur_issue INTEGER NOT NULL DEFAULT 0,
    reviewed INTEGER NOT NULL DEFAULT 0,
    cover_photo_id INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS operations (
    batch_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    op_type TEXT NOT NULL,
    photo_count INTEGER NOT NULL DEFAULT 0,
    file_count INTEGER NOT NULL DEFAULT 0,
    total_bytes INTEGER NOT NULL DEFAULT 0,
    items_json TEXT NOT NULL DEFAULT '[]',
    reverted INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class ProjectDB:
    """Thread-safe SQLite WAL repository for a single photo project folder."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn.execute("PRAGMA busy_timeout=15000;")
            self._conn.executescript(SCHEMA_SQL)
            cols = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(photos)").fetchall()
            }
            if "manual_weight" not in cols:
                self._conn.execute(
                    "ALTER TABLE photos ADD COLUMN manual_weight REAL NOT NULL DEFAULT 0.0"
                )
            if "retouch_json" not in cols:
                self._conn.execute(
                    "ALTER TABLE photos ADD COLUMN retouch_json TEXT NOT NULL DEFAULT ''"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return row["value"]

    def set_settings(self, mapping: dict[str, Any]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [(k, json.dumps(v, ensure_ascii=False)) for k, v in mapping.items()],
            )
            self._conn.commit()

    def get_all_settings(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM settings").fetchall()
        result: dict[str, Any] = {}
        for r in rows:
            try:
                result[r["key"]] = json.loads(r["value"])
            except Exception:
                result[r["key"]] = r["value"]
        return result

    def get_cached_signatures(self) -> dict[str, dict[str, Any]]:
        """Return existing photo records keyed by unit_key for incremental scanning."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, unit_key, file_size, mtime_ns, thumb_name, status "
                "FROM photos"
            ).fetchall()
        return {r["unit_key"]: dict(r) for r in rows}

    def mark_missing_units_deleted(self, active_unit_keys: set[str]) -> int:
        """Remove active DB entries whose files no longer exist on disk."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, unit_key FROM photos WHERE status = 'active'"
            ).fetchall()
            to_delete = [(r["id"],) for r in rows if r["unit_key"] not in active_unit_keys]
            if not to_delete:
                return 0
            self._conn.executemany("DELETE FROM photos WHERE id = ?", to_delete)
            self._conn.commit()
            return len(to_delete)

    def upsert_analyzed_batch(self, records: list[dict[str, Any]]) -> None:
        """Insert or update a batch of analyzed photo records."""
        if not records:
            return
        now = time.time()
        sql = """
        INSERT INTO photos (
            unit_key, rel_dir, stem, primary_rel_path, preview_rel_path,
            associated_files_json, format_label, file_size, mtime_ns,
            width, height, capture_ts, has_exif_time, exif_json, thumb_name,
            dhash, embedding, color_hist, faces_json, face_count,
            primary_face_count, blink_status, smile_score, raw_sharpness,
            exposure_score, overexposed_pct, underexposed_pct, mean_luma,
            status, updated_at
        ) VALUES (
            :unit_key, :rel_dir, :stem, :primary_rel_path, :preview_rel_path,
            :associated_files_json, :format_label, :file_size, :mtime_ns,
            :width, :height, :capture_ts, :has_exif_time, :exif_json, :thumb_name,
            :dhash, :embedding, :color_hist, :faces_json, :face_count,
            :primary_face_count, :blink_status, :smile_score, :raw_sharpness,
            :exposure_score, :overexposed_pct, :underexposed_pct, :mean_luma,
            'active', :updated_at
        )
        ON CONFLICT(unit_key) DO UPDATE SET
            rel_dir=excluded.rel_dir,
            stem=excluded.stem,
            primary_rel_path=excluded.primary_rel_path,
            preview_rel_path=excluded.preview_rel_path,
            associated_files_json=excluded.associated_files_json,
            format_label=excluded.format_label,
            file_size=excluded.file_size,
            mtime_ns=excluded.mtime_ns,
            width=excluded.width,
            height=excluded.height,
            capture_ts=excluded.capture_ts,
            has_exif_time=excluded.has_exif_time,
            exif_json=excluded.exif_json,
            thumb_name=excluded.thumb_name,
            dhash=excluded.dhash,
            embedding=excluded.embedding,
            color_hist=excluded.color_hist,
            faces_json=excluded.faces_json,
            face_count=excluded.face_count,
            primary_face_count=excluded.primary_face_count,
            blink_status=excluded.blink_status,
            smile_score=excluded.smile_score,
            raw_sharpness=excluded.raw_sharpness,
            exposure_score=excluded.exposure_score,
            overexposed_pct=excluded.overexposed_pct,
            underexposed_pct=excluded.underexposed_pct,
            mean_luma=excluded.mean_luma,
            status='active',
            updated_at=excluded.updated_at
        """
        payload = []
        for rec in records:
            item = dict(rec)
            item["updated_at"] = now
            payload.append(item)
        with self._lock:
            self._conn.executemany(sql, payload)
            self._conn.commit()

    def update_cached_unit_metadata(self, updates: list[dict[str, Any]]) -> None:
        """Update paired files / paths if sidecar changed on an otherwise cached unit."""
        if not updates:
            return
        with self._lock:
            self._conn.executemany(
                "UPDATE photos SET associated_files_json=:associated_files_json, "
                "format_label=:format_label, preview_rel_path=:preview_rel_path, "
                "file_size=:file_size, mtime_ns=:mtime_ns, status='active' "
                "WHERE unit_key=:unit_key",
                updates,
            )
            self._conn.commit()

    def get_active_photos_for_clustering(self) -> list[dict[str, Any]]:
        """Fetch all active photo feature rows needed for clustering & scoring."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, unit_key, rel_dir, stem, primary_rel_path, preview_rel_path,
                       associated_files_json, format_label, file_size, width, height,
                       capture_ts, has_exif_time, thumb_name, dhash, embedding, color_hist,
                       faces_json, face_count, primary_face_count, blink_status, smile_score,
                       raw_sharpness, exposure_score, overexposed_pct, underexposed_pct,
                       mean_luma, group_id, ai_rank, ai_score, group_sharpness,
                       manual_weight, tags_json, decision, user_locked
                FROM photos
                WHERE status = 'active'
                ORDER BY capture_ts ASC, primary_rel_path ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def save_clustering_results(
        self,
        photo_updates: list[dict[str, Any]],
        group_rows: list[dict[str, Any]],
        preserve_reviewed: bool = True,
    ) -> None:
        """Persist computed group assignments, AI ranks/scores/tags, and group summaries."""
        now = time.time()
        with self._lock:
            prev_reviewed: dict[int, int] = {}
            if preserve_reviewed:
                for r in self._conn.execute(
                    "SELECT group_id, reviewed FROM groups WHERE reviewed = 1"
                ).fetchall():
                    prev_reviewed[r["group_id"]] = r["reviewed"]

            self._conn.executemany(
                """
                UPDATE photos SET
                    group_id = :group_id,
                    ai_rank = :ai_rank,
                    ai_score = :ai_score,
                    group_sharpness = :group_sharpness,
                    tags_json = :tags_json,
                    decision = :decision,
                    user_locked = :user_locked,
                    updated_at = :updated_at
                WHERE id = :id
                """,
                [{**p, "updated_at": now} for p in photo_updates],
            )
            self._conn.execute("DELETE FROM groups")
            self._conn.executemany(
                """
                INSERT INTO groups (
                    group_id, photo_count, kept_count, rejected_count,
                    total_bytes, reclaim_bytes, start_ts, end_ts,
                    has_blink_issue, has_blur_issue, reviewed, cover_photo_id
                ) VALUES (
                    :group_id, :photo_count, :kept_count, :rejected_count,
                    :total_bytes, :reclaim_bytes, :start_ts, :end_ts,
                    :has_blink_issue, :has_blur_issue, :reviewed, :cover_photo_id
                )
                """,
                [
                    {
                        **g,
                        "reviewed": prev_reviewed.get(g["group_id"], g.get("reviewed", 0)),
                    }
                    for g in group_rows
                ],
            )
            self._conn.commit()

    def recompute_group_stats(self, group_ids: list[int] | None = None) -> None:
        """Refresh group kept/rejected counts and reclaimable bytes from active photos."""
        with self._lock:
            if group_ids is None:
                target_ids = [
                    r["group_id"]
                    for r in self._conn.execute("SELECT group_id FROM groups").fetchall()
                ]
            else:
                target_ids = list(set(group_ids))
            for gid in target_ids:
                row = self._conn.execute(
                    """
                    SELECT
                        COUNT(*) AS photo_count,
                        SUM(CASE WHEN decision = 'keep' THEN 1 ELSE 0 END) AS kept_count,
                        SUM(CASE WHEN decision = 'reject' THEN 1 ELSE 0 END) AS rejected_count,
                        COALESCE(SUM(file_size), 0) AS total_bytes,
                        COALESCE(SUM(CASE WHEN decision = 'reject' THEN file_size ELSE 0 END), 0) AS reclaim_bytes
                    FROM photos
                    WHERE status = 'active' AND group_id = ?
                    """,
                    (gid,),
                ).fetchone()
                if not row or row["photo_count"] == 0:
                    self._conn.execute("DELETE FROM groups WHERE group_id = ?", (gid,))
                else:
                    self._conn.execute(
                        """
                        UPDATE groups SET
                            photo_count = ?,
                            kept_count = ?,
                            rejected_count = ?,
                            total_bytes = ?,
                            reclaim_bytes = ?
                        WHERE group_id = ?
                        """,
                        (
                            row["photo_count"],
                            row["kept_count"] or 0,
                            row["rejected_count"] or 0,
                            row["total_bytes"] or 0,
                            row["reclaim_bytes"] or 0,
                            gid,
                        ),
                    )
            self._conn.commit()

    def get_project_summary(self) -> dict[str, Any]:
        """Return project-wide counters for header & staging summary."""
        with self._lock:
            active = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS active_photos,
                    SUM(CASE WHEN decision = 'keep' THEN 1 ELSE 0 END) AS keep_count,
                    SUM(CASE WHEN decision = 'reject' THEN 1 ELSE 0 END) AS reject_count,
                    COALESCE(SUM(file_size), 0) AS active_bytes,
                    COALESCE(SUM(CASE WHEN decision = 'reject' THEN file_size ELSE 0 END), 0) AS reclaim_bytes,
                    SUM(CASE WHEN blink_status IN ('closed', 'half') THEN 1 ELSE 0 END) AS blink_count,
                    SUM(CASE WHEN tags_json LIKE '%糊片%' THEN 1 ELSE 0 END) AS blur_count
                FROM photos WHERE status = 'active'
                """
            ).fetchone()
            grp = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_groups,
                    SUM(CASE WHEN photo_count > 1 THEN 1 ELSE 0 END) AS multi_groups,
                    SUM(CASE WHEN photo_count = 1 THEN 1 ELSE 0 END) AS singleton_groups,
                    SUM(CASE WHEN reviewed = 1 THEN 1 ELSE 0 END) AS reviewed_groups
                FROM groups
                """
            ).fetchone()
            staged = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS staged_photos,
                    COALESCE(SUM(file_size), 0) AS staged_bytes
                FROM photos WHERE status = 'staged'
                """
            ).fetchone()

        settings = self.get_all_settings()
        return {
            "active_photos": active["active_photos"] or 0,
            "keep_count": active["keep_count"] or 0,
            "reject_count": active["reject_count"] or 0,
            "active_bytes": active["active_bytes"] or 0,
            "reclaim_bytes": active["reclaim_bytes"] or 0,
            "blink_count": active["blink_count"] or 0,
            "blur_count": active["blur_count"] or 0,
            "total_groups": grp["total_groups"] or 0,
            "multi_groups": grp["multi_groups"] or 0,
            "singleton_groups": grp["singleton_groups"] or 0,
            "reviewed_groups": grp["reviewed_groups"] or 0,
            "staged_photos": staged["staged_photos"] or 0,
            "staged_bytes": staged["staged_bytes"] or 0,
            "settings": settings,
        }

    def list_groups(
        self, filter_mode: str = "all", offset: int = 0, limit: int = 200
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated group rows joined with cover photo metadata."""
        where_clauses = ["g.photo_count > 0"]
        if filter_mode == "multi":
            where_clauses.append("g.photo_count > 1")
        elif filter_mode == "singleton":
            where_clauses.append("g.photo_count = 1")
        elif filter_mode == "issues":
            where_clauses.append("(g.has_blink_issue = 1 OR g.has_blur_issue = 1)")
        elif filter_mode == "unreviewed":
            where_clauses.append("g.reviewed = 0 AND g.photo_count > 1")

        where_sql = " AND ".join(where_clauses)
        with self._lock:
            total = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM groups g WHERE {where_sql}"
            ).fetchone()["cnt"]
            rows = self._conn.execute(
                f"""
                SELECT g.*, p.primary_rel_path AS cover_path, p.format_label AS cover_format,
                       p.ai_score AS cover_score, p.blink_status AS cover_blink
                FROM groups g
                LEFT JOIN photos p ON g.cover_photo_id = p.id
                WHERE {where_sql}
                ORDER BY g.start_ts ASC, g.group_id ASC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows], int(total)

    def _serialize_photo_row(self, row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        for json_col, out_key, default in (
            ("associated_files_json", "associated_files", []),
            ("exif_json", "exif", {}),
            ("faces_json", "faces", []),
            ("tags_json", "tags", []),
            ("staged_files_json", "staged_files", []),
        ):
            raw_val = d.pop(json_col, None)
            if raw_val is None:
                d[out_key] = default
            else:
                try:
                    d[out_key] = json.loads(raw_val)
                except Exception:
                    d[out_key] = default
        d.pop("embedding", None)
        d.pop("color_hist", None)
        raw_retouch = d.pop("retouch_json", None)
        if raw_retouch:
            try:
                d["retouch"] = json.loads(raw_retouch)
            except Exception:
                d["retouch"] = None
        else:
            d["retouch"] = None
        return d

    def get_group_photos(self, group_id: int, sort_by: str = "rank") -> list[dict[str, Any]]:
        """Return all active photos belonging to a group."""
        order_sql = (
            "ai_rank ASC, ai_score DESC, capture_ts ASC"
            if sort_by == "rank"
            else "capture_ts ASC, primary_rel_path ASC"
        )
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, unit_key, rel_dir, stem, primary_rel_path, preview_rel_path,
                       associated_files_json, format_label, file_size, width, height,
                       capture_ts, has_exif_time, exif_json, thumb_name, faces_json,
                       face_count, primary_face_count, blink_status, smile_score,
                       raw_sharpness, exposure_score, overexposed_pct, underexposed_pct,
                       mean_luma, group_id, ai_rank, ai_score, group_sharpness,
                       manual_weight, retouch_json, tags_json, decision, user_locked, status
                FROM photos
                WHERE status = 'active' AND group_id = ?
                ORDER BY {order_sql}
                """,
                (group_id,),
            ).fetchall()
        return [self._serialize_photo_row(r) for r in rows]

    def list_photos(
        self,
        filter_mode: str = "all",
        sort_by: str = "time",
        offset: int = 0,
        limit: int = 120,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated active photos across the whole project."""
        where_clauses = ["status = 'active'"]
        if filter_mode == "keep":
            where_clauses.append("decision = 'keep'")
        elif filter_mode == "reject":
            where_clauses.append("decision = 'reject'")
        elif filter_mode == "blink":
            where_clauses.append("blink_status IN ('closed', 'half')")
        elif filter_mode == "blur":
            where_clauses.append("tags_json LIKE '%糊片%'")

        where_sql = " AND ".join(where_clauses)
        order_map = {
            "time": "capture_ts ASC, primary_rel_path ASC",
            "score_desc": "ai_score DESC, capture_ts ASC",
            "score_asc": "ai_score ASC, capture_ts ASC",
            "size_desc": "file_size DESC, capture_ts ASC",
        }
        order_sql = order_map.get(sort_by, order_map["time"])

        with self._lock:
            total = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM photos WHERE {where_sql}"
            ).fetchone()["cnt"]
            rows = self._conn.execute(
                f"""
                SELECT id, unit_key, rel_dir, stem, primary_rel_path, preview_rel_path,
                       associated_files_json, format_label, file_size, width, height,
                       capture_ts, has_exif_time, exif_json, thumb_name, faces_json,
                       face_count, primary_face_count, blink_status, smile_score,
                       raw_sharpness, exposure_score, overexposed_pct, underexposed_pct,
                       mean_luma, group_id, ai_rank, ai_score, group_sharpness,
                       manual_weight, retouch_json, tags_json, decision, user_locked, status
                FROM photos
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [self._serialize_photo_row(r) for r in rows], int(total)

    def get_photo_by_id(self, photo_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM photos WHERE id = ?", (photo_id,)
            ).fetchone()
        if row is None:
            return None
        return self._serialize_photo_row(row)

    def set_photo_decisions(
        self, photo_ids: list[int], decision: str, lock: bool = True
    ) -> list[int]:
        """Update keep/reject decision for one or more photos and refresh group stats."""
        if not photo_ids or decision not in ("keep", "reject"):
            return []
        now = time.time()
        lock_val = 1 if lock else 0
        placeholders = ",".join("?" for _ in photo_ids)
        with self._lock:
            grp_rows = self._conn.execute(
                f"SELECT DISTINCT group_id FROM photos WHERE id IN ({placeholders})",
                photo_ids,
            ).fetchall()
            affected_groups = [r["group_id"] for r in grp_rows]
            self._conn.execute(
                f"UPDATE photos SET decision = ?, user_locked = ?, updated_at = ? "
                f"WHERE id IN ({placeholders}) AND status = 'active'",
                [decision, lock_val, now, *photo_ids],
            )
            self._conn.commit()
        self.recompute_group_stats(affected_groups)
        return affected_groups

    def set_photo_manual_weight(self, photo_id: int, weight: float) -> int | None:
        """Update manual_weight for a single photo and return its group_id."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT group_id FROM photos WHERE id = ? AND status = 'active'",
                (photo_id,),
            ).fetchone()
            if not row:
                return None
            self._conn.execute(
                "UPDATE photos SET manual_weight = ?, updated_at = ? WHERE id = ?",
                (float(weight), now, photo_id),
            )
            self._conn.commit()
            return int(row["group_id"])

    def update_group_photo_ranks(self, photo_updates: list[dict[str, Any]]) -> None:
        """Persist updated ai_rank, ai_score, tags_json, decision, user_locked for one group."""
        if not photo_updates:
            return
        now = time.time()
        with self._lock:
            self._conn.executemany(
                """
                UPDATE photos SET
                    ai_rank = :ai_rank,
                    ai_score = :ai_score,
                    group_sharpness = :group_sharpness,
                    tags_json = :tags_json,
                    decision = :decision,
                    user_locked = :user_locked,
                    updated_at = :updated_at
                WHERE id = :id
                """,
                [{**p, "updated_at": now} for p in photo_updates],
            )
            self._conn.commit()

    def set_photo_retouch(self, photo_id: int, recipe: dict[str, Any] | None) -> bool:
        """Persist per-photo retouch recipe JSON (or clear when None)."""
        now = time.time()
        val = json.dumps(recipe, ensure_ascii=False) if recipe else ""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE photos SET retouch_json = ?, updated_at = ? WHERE id = ? AND status = 'active'",
                (val, now, photo_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def apply_retouch_to_kept(self, recipe: dict[str, Any]) -> int:
        """Apply a retouch recipe to all active kept photos."""
        now = time.time()
        val = json.dumps(recipe, ensure_ascii=False)
        with self._lock:
            cur = self._conn.execute(
                "UPDATE photos SET retouch_json = ?, updated_at = ? WHERE status = 'active' AND decision = 'keep'",
                (val, now),
            )
            self._conn.commit()
            return cur.rowcount

    def get_kept_photos_for_export(self, photo_ids: list[int] | None = None) -> list[dict[str, Any]]:
        """Fetch active kept photos (or explicit photo_ids) along with retouch recipes."""
        with self._lock:
            if photo_ids:
                placeholders = ",".join("?" for _ in photo_ids)
                rows = self._conn.execute(
                    f"SELECT * FROM photos WHERE status = 'active' AND id IN ({placeholders}) "
                    f"ORDER BY capture_ts ASC, primary_rel_path ASC",
                    photo_ids,
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM photos WHERE status = 'active' AND decision = 'keep' "
                    "ORDER BY capture_ts ASC, primary_rel_path ASC"
                ).fetchall()
        return [self._serialize_photo_row(r) for r in rows]

    def set_group_reviewed(self, group_id: int, reviewed: bool = True) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE groups SET reviewed = ? WHERE group_id = ?",
                (1 if reviewed else 0, group_id),
            )
            self._conn.commit()

    def get_active_rejected_photos(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM photos WHERE status = 'active' AND decision = 'reject' "
                "ORDER BY group_id ASC, capture_ts ASC"
            ).fetchall()
        return [self._serialize_photo_row(r) for r in rows]

    def get_active_photos_for_xmp(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, primary_rel_path, decision, ai_score, tags_json "
                "FROM photos WHERE status = 'active'"
            ).fetchall()
        return [self._serialize_photo_row(r) for r in rows]

    def get_staged_photos(self, photo_ids: list[int] | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if photo_ids:
                placeholders = ",".join("?" for _ in photo_ids)
                rows = self._conn.execute(
                    f"SELECT * FROM photos WHERE status = 'staged' AND id IN ({placeholders})",
                    photo_ids,
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM photos WHERE status = 'staged' ORDER BY updated_at DESC"
                ).fetchall()
        return [self._serialize_photo_row(r) for r in rows]

    def mark_photos_staged(
        self, staged_items: list[dict[str, Any]], batch_record: dict[str, Any]
    ) -> None:
        """Mark moved photos as staged and record the batch operation."""
        now = time.time()
        with self._lock:
            affected_groups = set()
            for item in staged_items:
                pid = item["photo_id"]
                row = self._conn.execute(
                    "SELECT group_id FROM photos WHERE id = ?", (pid,)
                ).fetchone()
                if row:
                    affected_groups.add(row["group_id"])
                self._conn.execute(
                    "UPDATE photos SET status = 'staged', staged_files_json = ?, updated_at = ? "
                    "WHERE id = ?",
                    (json.dumps(item["moves"], ensure_ascii=False), now, pid),
                )
            self._conn.execute(
                """
                INSERT INTO operations (batch_id, created_at, op_type, photo_count, file_count, total_bytes, items_json, reverted)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    batch_record["batch_id"],
                    batch_record["created_at"],
                    batch_record["op_type"],
                    batch_record["photo_count"],
                    batch_record["file_count"],
                    batch_record["total_bytes"],
                    json.dumps(batch_record["items"], ensure_ascii=False),
                ),
            )
            self._conn.commit()
        self.recompute_group_stats(list(affected_groups))

    def mark_photos_restored(
        self, restored_ids: list[int], batch_id: str | None = None
    ) -> None:
        """Restore staged photos back to active status."""
        if not restored_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in restored_ids)
        with self._lock:
            grp_rows = self._conn.execute(
                f"SELECT DISTINCT group_id FROM photos WHERE id IN ({placeholders})",
                restored_ids,
            ).fetchall()
            affected_groups = [r["group_id"] for r in grp_rows]
            self._conn.execute(
                f"UPDATE photos SET status = 'active', decision = 'keep', user_locked = 1, "
                f"staged_files_json = '[]', updated_at = ? WHERE id IN ({placeholders})",
                [now, *restored_ids],
            )
            if batch_id:
                self._conn.execute(
                    "UPDATE operations SET reverted = 1 WHERE batch_id = ?", (batch_id,)
                )
            self._conn.commit()
        self.recompute_group_stats(affected_groups)

    def mark_staged_purged(self, photo_ids: list[int], op_type: str) -> None:
        """Mark staged photos as deleted after recycle/permanent purge."""
        if not photo_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in photo_ids)
        with self._lock:
            self._conn.execute(
                f"UPDATE photos SET status = 'deleted', staged_files_json = '[]', updated_at = ? "
                f"WHERE id IN ({placeholders})",
                [now, *photo_ids],
            )
            self._conn.execute(
                "UPDATE operations SET reverted = 1 WHERE op_type = 'stage_move' AND reverted = 0"
            )
            self._conn.commit()

    def get_operations(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM operations ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["items"] = json.loads(d.pop("items_json", "[]"))
            except Exception:
                d["items"] = []
            out.append(d)
        return out

    def get_operation_by_id(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM operations WHERE batch_id = ?", (batch_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["items"] = json.loads(d.pop("items_json", "[]"))
        except Exception:
            d["items"] = []
        return d


def record_recent_folder(folder_path: str, summary: dict[str, Any] | None = None) -> None:
    """Persist folder entry in the global recent_folders.json registry."""
    registry_path = get_recent_folders_path()
    norm = normalize_folder_path(folder_path)
    entries: list[dict[str, Any]] = []
    if registry_path.exists():
        try:
            entries = json.loads(registry_path.read_text(encoding="utf-8"))
        except Exception:
            entries = []

    filtered = [
        e for e in entries if normalize_folder_path(e.get("path", "")) != norm
    ]
    new_entry = {
        "path": str(Path(folder_path).resolve()),
        "name": Path(folder_path).resolve().name or str(Path(folder_path).resolve()),
        "last_opened": time.time(),
        "active_photos": (summary or {}).get("active_photos", 0),
        "keep_count": (summary or {}).get("keep_count", 0),
        "reject_count": (summary or {}).get("reject_count", 0),
        "active_bytes": (summary or {}).get("active_bytes", 0),
    }
    filtered.insert(0, new_entry)
    registry_path.write_text(
        json.dumps(filtered[:15], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_recent_folders() -> list[dict[str, Any]]:
    registry_path = get_recent_folders_path()
    if not registry_path.exists():
        return []
    try:
        entries = json.loads(registry_path.read_text(encoding="utf-8"))
        return [e for e in entries if Path(e.get("path", "")).exists()]
    except Exception:
        return []
