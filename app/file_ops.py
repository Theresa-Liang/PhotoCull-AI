"""Safe non-destructive staging (_待删除), rollback, Recycle Bin purge, and XMP export."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from send2trash import send2trash

from app.config import OPERATIONS_MANIFEST_NAME, STAGING_DIR_NAME
from app.database import ProjectDB


def _unique_target_path(target: Path) -> Path:
    """Return a collision-free path by appending _1, _2... before extension if needed."""
    if not target.exists():
        return target
    stem = target.stem
    suffix = target.suffix
    parent = target.parent
    counter = 1
    while True:
        cand = parent / f"{stem} ({counter}){suffix}"
        if not cand.exists():
            return cand
        counter += 1


def _cleanup_empty_dirs(base_dir: Path, remove_root_if_empty: bool = False) -> None:
    if not base_dir.exists() or not base_dir.is_dir():
        return
    for dirpath, _, _ in os.walk(base_dir, topdown=False):
        p = Path(dirpath)
        if p == base_dir and not remove_root_if_empty:
            continue
        try:
            if not any(p.iterdir()):
                p.rmdir()
        except OSError:
            pass


def _append_manifest(staging_dir: Path, batch_record: dict[str, Any]) -> None:
    manifest_path = staging_dir / OPERATIONS_MANIFEST_NAME
    history: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            history = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.insert(0, batch_record)
    manifest_path.write_text(
        json.dumps(history[:100], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _safe_move_file(src: Path, dst: Path) -> None:
    """Move a file cleanly, clearing read-only attributes on PermissionError before retrying."""
    try:
        shutil.move(str(src), str(dst))
    except PermissionError:
        os.chmod(src, 0o666)
        shutil.move(str(src), str(dst))


def move_rejected_to_staging(root_dir: str | Path, db: ProjectDB) -> dict[str, Any]:
    """Move all active rejected PhotoUnits (with paired RAW+JPG+XMP) into _待删除."""
    root = Path(root_dir).resolve()
    staging_dir = root / STAGING_DIR_NAME
    rejected = db.get_active_rejected_photos()
    if not rejected:
        return {
            "moved_photos": 0,
            "moved_files": 0,
            "total_bytes": 0,
            "failed_count": 0,
            "failed_files": [],
            "batch_id": "",
        }

    staging_dir.mkdir(parents=True, exist_ok=True)
    batch_id = f"batch_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    staged_items: list[dict[str, Any]] = []
    failed_files: list[dict[str, str]] = []
    total_files = 0
    total_bytes = 0

    for photo in rejected:
        assoc_files: list[str] = list(photo.get("associated_files", []))
        # Also include sibling .xmp/.XMP created after scanning (e.g., via XMP export)
        prim_p = root / photo["primary_rel_path"]
        known_lower = {f.lower() for f in assoc_files}
        for ext in (".xmp", ".XMP"):
            sib = prim_p.with_suffix(ext)
            if sib.exists() and sib.is_file():
                sib_rel = str(sib.relative_to(root)).replace("\\", "/")
                if sib_rel.lower() not in known_lower:
                    assoc_files.append(sib_rel)
                    known_lower.add(sib_rel.lower())

        moves: list[dict[str, str]] = []
        photo_bytes = 0

        for rel_str in assoc_files:
            src = root / rel_str
            if not src.exists() or not src.is_file():
                continue
            try:
                fsize = src.stat().st_size
            except OSError:
                fsize = 0
            dst_raw = staging_dir / rel_str
            dst_raw.parent.mkdir(parents=True, exist_ok=True)
            dst = _unique_target_path(dst_raw)
            try:
                _safe_move_file(src, dst)
                dst_rel = str(dst.relative_to(root)).replace("\\", "/")
                moves.append({"src_rel": rel_str.replace("\\", "/"), "dst_rel": dst_rel})
                total_files += 1
                photo_bytes += fsize
            except OSError as exc:
                failed_files.append({"file": rel_str, "reason": str(exc)})

        if moves:
            total_bytes += photo_bytes
            staged_items.append(
                {
                    "photo_id": photo["id"],
                    "primary_rel_path": photo["primary_rel_path"],
                    "file_size": photo_bytes,
                    "moves": moves,
                }
            )

    if not staged_items:
        return {
            "moved_photos": 0,
            "moved_files": 0,
            "total_bytes": 0,
            "failed_count": len(failed_files),
            "failed_files": failed_files[:10],
            "batch_id": "",
        }

    batch_record = {
        "batch_id": batch_id,
        "created_at": time.time(),
        "op_type": "stage_move",
        "photo_count": len(staged_items),
        "file_count": total_files,
        "total_bytes": total_bytes,
        "items": staged_items,
    }
    _append_manifest(staging_dir, batch_record)
    db.mark_photos_staged(staged_items, batch_record)
    return {
        "moved_photos": len(staged_items),
        "moved_files": total_files,
        "total_bytes": total_bytes,
        "failed_count": len(failed_files),
        "failed_files": failed_files[:10],
        "batch_id": batch_id,
    }


def restore_from_staging(
    root_dir: str | Path,
    db: ProjectDB,
    batch_id: str | None = None,
    photo_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Restore staged files back to their original paths."""
    root = Path(root_dir).resolve()
    staging_dir = root / STAGING_DIR_NAME

    target_photo_ids = photo_ids
    if batch_id and not target_photo_ids:
        op = db.get_operation_by_id(batch_id)
        if op:
            target_photo_ids = [int(it["photo_id"]) for it in op.get("items", [])]

    staged_photos = db.get_staged_photos(target_photo_ids)
    if not staged_photos:
        return {"restored_photos": 0, "restored_files": 0}

    restored_ids: list[int] = []
    restored_files = 0

    for photo in staged_photos:
        moves = photo.get("staged_files", [])
        any_restored = False
        for mv in moves:
            dst = root / mv["dst_rel"]
            src = root / mv["src_rel"]
            if dst.exists() and dst.is_file():
                src.parent.mkdir(parents=True, exist_ok=True)
                final_src = _unique_target_path(src)
                shutil.move(str(dst), str(final_src))
                restored_files += 1
                any_restored = True
            elif src.exists():
                any_restored = True
        if any_restored:
            restored_ids.append(photo["id"])

    db.mark_photos_restored(restored_ids, batch_id=batch_id)
    _cleanup_empty_dirs(staging_dir, remove_root_if_empty=False)
    return {
        "restored_photos": len(restored_ids),
        "restored_files": restored_files,
    }


def get_staging_status(root_dir: str | Path, db: ProjectDB) -> dict[str, Any]:
    root = Path(root_dir).resolve()
    staging_dir = root / STAGING_DIR_NAME
    staged = db.get_staged_photos()
    staged_files = sum(len(p.get("staged_files", [])) for p in staged)
    staged_bytes = sum(int(p.get("file_size", 0)) for p in staged)
    operations = db.get_operations(limit=25)
    return {
        "staging_dir": str(staging_dir),
        "exists": staging_dir.exists(),
        "staged_photos": len(staged),
        "staged_files": staged_files,
        "staged_bytes": staged_bytes,
        "operations": operations,
    }


def purge_staging(
    root_dir: str | Path, db: ProjectDB, mode: str = "recycle"
) -> dict[str, Any]:
    """
    Purge all staged files either to the Windows Recycle Bin ('recycle')
    or permanently ('permanent').
    """
    if mode not in ("recycle", "permanent"):
        raise ValueError("不支持的清理模式")

    root = Path(root_dir).resolve()
    staging_dir = root / STAGING_DIR_NAME
    staged = db.get_staged_photos()

    purged_ids: list[int] = []
    purged_files = 0
    purged_bytes = 0

    for photo in staged:
        moves = photo.get("staged_files", [])
        for mv in moves:
            target = root / mv["dst_rel"]
            if target.exists():
                try:
                    purged_bytes += target.stat().st_size
                except OSError:
                    pass
                if mode == "recycle":
                    send2trash(os.path.normpath(str(target)))
                else:
                    target.unlink()
                purged_files += 1
        purged_ids.append(photo["id"])

    db.mark_staged_purged(purged_ids, op_type=f"purge_{mode}")

    manifest_path = staging_dir / OPERATIONS_MANIFEST_NAME
    if manifest_path.exists() and not db.get_staged_photos():
        try:
            if mode == "recycle":
                send2trash(os.path.normpath(str(manifest_path)))
            else:
                manifest_path.unlink()
        except Exception:
            pass

    _cleanup_empty_dirs(staging_dir, remove_root_if_empty=True)
    return {
        "purged_photos": len(purged_ids),
        "purged_files": purged_files,
        "purged_bytes": purged_bytes,
        "mode": mode,
    }


_XMP_TEMPLATE = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmp:Rating="{rating}"
    xmp:Label="{label}"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def export_xmp_ratings(root_dir: str | Path, db: ProjectDB) -> dict[str, Any]:
    """Write Adobe-compatible XMP sidecars (Rating 5/Green for keep, Rating 1/Red for reject)."""
    root = Path(root_dir).resolve()
    photos = db.get_active_photos_for_xmp()
    written = 0

    for photo in photos:
        primary = root / photo["primary_rel_path"]
        xmp_path = primary.with_suffix(".xmp")
        if not xmp_path.exists():
            alt_xmp = primary.with_suffix(".XMP")
            if alt_xmp.exists():
                xmp_path = alt_xmp

        is_keep = photo["decision"] == "keep"
        rating = "5" if is_keep else "1"
        label = "Green" if is_keep else "Red"

        if xmp_path.exists():
            text = xmp_path.read_text(encoding="utf-8", errors="ignore")
            if "<rdf:Description" not in text:
                xmp_path.write_text(
                    _XMP_TEMPLATE.format(rating=rating, label=label), encoding="utf-8"
                )
            else:
                if "xmlns:xmp=" not in text:
                    text = text.replace(
                        "<rdf:Description ",
                        '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" ',
                        1,
                    )
                if re.search(r'xmp:Rating="[^"]*"', text):
                    text = re.sub(r'xmp:Rating="[^"]*"', f'xmp:Rating="{rating}"', text)
                else:
                    text = text.replace(
                        "<rdf:Description ", f'<rdf:Description xmp:Rating="{rating}" ', 1
                    )
                if re.search(r'xmp:Label="[^"]*"', text):
                    text = re.sub(r'xmp:Label="[^"]*"', f'xmp:Label="{label}"', text)
                else:
                    text = text.replace(
                        "<rdf:Description ", f'<rdf:Description xmp:Label="{label}" ', 1
                    )
                xmp_path.write_text(text, encoding="utf-8")
        else:
            xmp_path.write_text(
                _XMP_TEMPLATE.format(rating=rating, label=label), encoding="utf-8"
            )
        written += 1

    return {"exported": written}


def open_in_explorer(path: str | Path) -> None:
    """Open a folder or highlight a file in Windows Explorer."""
    target = Path(path).resolve()
    if target.is_file():
        subprocess.Popen(["explorer", "/select,", str(target)])
    else:
        target.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["explorer", str(target)])
