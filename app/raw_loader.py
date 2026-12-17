"""High-speed RAW + JPG + Sidecar discovery, EXIF extraction, and preview decoding."""

from __future__ import annotations

import io
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import exifread
import rawpy
from PIL import Image, ImageOps

from app.config import (
    ALL_PHOTO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    PREVIEW_MAX_EDGE,
    RAW_EXTENSIONS,
    SIDECAR_EXTENSIONS,
    SKIP_DIRS,
    THUMB_MAX_EDGE,
)

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


_EXIF_DT_RE = re.compile(r"(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})")


def _parse_exif_datetime(dt_str: str | None, subsec_str: str | None = None) -> float | None:
    if not dt_str:
        return None
    m = _EXIF_DT_RE.search(str(dt_str).strip())
    if not m:
        return None
    try:
        year, month, day, hour, minute, second = map(int, m.groups())
        dt = datetime(year, month, day, hour, minute, second)
        ts = dt.timestamp()
        if subsec_str:
            digits = re.sub(r"\D", "", str(subsec_str).strip())
            if digits:
                ts += int(digits) / (10 ** len(digits))
        return ts
    except Exception:
        return None


def _parse_ratio_tag(val: Any) -> float | None:
    if val is None:
        return None
    try:
        if hasattr(val, "values") and val.values:
            v = val.values[0]
            if hasattr(v, "num") and hasattr(v, "den"):
                return float(v.num) / float(v.den) if v.den else None
            return float(v)
        s = str(val).strip()
        if "/" in s:
            a, b = s.split("/", 1)
            return float(a) / float(b) if float(b) != 0 else None
        return float(s)
    except Exception:
        return None


def _format_shutter(val: Any) -> str:
    r = _parse_ratio_tag(val)
    if r is None or r <= 0:
        return str(val) if val else ""
    if r >= 1.0:
        return f"{r:.1f}s" if r % 1 else f"{int(r)}s"
    denom = round(1.0 / r)
    return f"1/{denom}s" if denom > 0 else f"{r:.3f}s"


def discover_photo_units(root_dir: str | Path, recursive: bool = True) -> list[dict[str, Any]]:
    """
    Scan root_dir for photos and pair same-stem RAW + JPG + Sidecar files into logical PhotoUnits.
    Skips _待删除 and system/cache folders.
    """
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"文件夹不存在: {root}")

    grouped: dict[tuple[str, str], list[Path]] = {}

    if recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames if d.lower() not in SKIP_DIRS and not d.startswith(".")
            ]
            dir_p = Path(dirpath)
            rel_dir = "" if dir_p == root else str(dir_p.relative_to(root))
            for fname in filenames:
                ext = Path(fname).suffix.lower()
                if ext in ALL_PHOTO_EXTENSIONS or ext in SIDECAR_EXTENSIONS:
                    stem = Path(fname).stem
                    key = (rel_dir.lower(), stem.lower())
                    grouped.setdefault(key, []).append(dir_p / fname)
    else:
        for entry in root.iterdir():
            if entry.is_file():
                ext = entry.suffix.lower()
                if ext in ALL_PHOTO_EXTENSIONS or ext in SIDECAR_EXTENSIONS:
                    key = ("", entry.stem.lower())
                    grouped.setdefault(key, []).append(entry)

    units: list[dict[str, Any]] = []
    for (rel_dir_lower, stem_lower), files in grouped.items():
        photo_files = [f for f in files if f.suffix.lower() in ALL_PHOTO_EXTENSIONS]
        if not photo_files:
            continue

        raw_files = sorted(
            [f for f in photo_files if f.suffix.lower() in RAW_EXTENSIONS],
            key=lambda p: p.name.lower(),
        )
        img_files = sorted(
            [f for f in photo_files if f.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda p: p.name.lower(),
        )
        sidecar_files = sorted(
            [f for f in files if f.suffix.lower() in SIDECAR_EXTENSIONS],
            key=lambda p: p.name.lower(),
        )

        primary = raw_files[0] if raw_files else img_files[0]
        # Prefer standard image (JPG/HEIC) for instant preview decoding if paired
        preview = img_files[0] if img_files else primary

        all_associated = sorted(photo_files + sidecar_files, key=lambda p: p.name.lower())
        total_size = 0
        max_mtime_ns = 0
        for fp in all_associated:
            try:
                st = fp.stat()
                total_size += st.st_size
                if st.st_mtime_ns > max_mtime_ns:
                    max_mtime_ns = st.st_mtime_ns
            except OSError:
                pass

        ext_labels: list[str] = []
        for f in raw_files + img_files:
            lbl = f.suffix.lstrip(".").upper()
            if lbl == "JPEG":
                lbl = "JPG"
            if lbl not in ext_labels:
                ext_labels.append(lbl)
        format_label = " + ".join(ext_labels)

        rel_dir = "" if primary.parent == root else str(primary.parent.relative_to(root))
        rel_dir_posix = rel_dir.replace("\\", "/") if rel_dir else ""
        primary_rel = str(primary.relative_to(root)).replace("\\", "/")
        preview_rel = str(preview.relative_to(root)).replace("\\", "/")
        assoc_rels = [str(f.relative_to(root)).replace("\\", "/") for f in all_associated]
        unit_key = f"{rel_dir_posix.lower()}/{primary.stem.lower()}".lstrip("/")

        units.append(
            {
                "unit_key": unit_key,
                "rel_dir": rel_dir_posix,
                "stem": primary.stem,
                "primary_rel_path": primary_rel,
                "preview_rel_path": preview_rel,
                "associated_files": assoc_rels,
                "format_label": format_label,
                "file_size": total_size,
                "mtime_ns": max_mtime_ns,
            }
        )

    units.sort(key=lambda u: u["primary_rel_path"].lower())
    return units


def extract_exif_metadata(
    primary_abs: str | Path,
    preview_abs: str | Path | None = None,
    fallback_jpeg_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Extract capture timestamp and camera EXIF quickly without decoding pixels."""
    primary_p = Path(primary_abs)
    preview_p = Path(preview_abs) if preview_abs else primary_p

    tags: dict[str, Any] = {}
    for target in dict.fromkeys([preview_p, primary_p]):
        try:
            with open(target, "rb") as f:
                tags = exifread.process_file(f, details=False)
            if tags and (
                "EXIF DateTimeOriginal" in tags or "Image DateTime" in tags
            ):
                break
        except Exception:
            continue

    dt_tag = (
        tags.get("EXIF DateTimeOriginal")
        or tags.get("Image DateTimeOriginal")
        or tags.get("EXIF DateTimeDigitized")
        or tags.get("Image DateTime")
    )
    subsec_tag = (
        tags.get("EXIF SubSecTimeOriginal")
        or tags.get("Image SubSecTimeOriginal")
        or tags.get("EXIF SubSecTimeDigitized")
        or tags.get("EXIF SubSecTime")
        or tags.get("Image SubSecTime")
    )
    capture_ts = _parse_exif_datetime(
        str(dt_tag) if dt_tag else None,
        str(subsec_tag) if subsec_tag else None,
    )
    has_exif_time = 1 if capture_ts is not None else 0

    if capture_ts is None and fallback_jpeg_bytes:
        try:
            with Image.open(io.BytesIO(fallback_jpeg_bytes)) as im:
                exif = im.getexif()
                dt_val = exif.get(36867) or exif.get(306)
                subsec_val = exif.get(37521)
                capture_ts = _parse_exif_datetime(dt_val, subsec_val)
                if capture_ts is not None:
                    has_exif_time = 1
        except Exception:
            pass

    if capture_ts is None:
        try:
            capture_ts = primary_p.stat().st_mtime
        except OSError:
            capture_ts = 0.0

    fnum = _parse_ratio_tag(tags.get("EXIF FNumber"))
    focal = _parse_ratio_tag(tags.get("EXIF FocalLength"))
    iso_val = str(tags.get("EXIF ISOSpeedRatings", "")).strip()
    shutter = _format_shutter(tags.get("EXIF ExposureTime"))
    camera_model = str(tags.get("Image Model", "")).strip()
    lens_model = str(tags.get("EXIF LensModel", "")).strip()

    exif_summary = {
        "datetime": str(dt_tag).strip() if dt_tag else "",
        "shutter": shutter,
        "aperture": f"f/{fnum:.1f}" if fnum else "",
        "iso": f"ISO {iso_val}" if iso_val else "",
        "focal_length": f"{int(round(focal))}mm" if focal else "",
        "camera": camera_model,
        "lens": lens_model,
    }
    return {
        "capture_ts": float(capture_ts),
        "has_exif_time": has_exif_time,
        "exif": exif_summary,
    }


def _apply_libraw_flip_if_needed(img: Image.Image, flip: int, raw_sizes: Any) -> Image.Image:
    """
    Apply LibRaw flip only when the embedded JPEG lacked its own EXIF Orientation
    and appears to still be in unrotated sensor orientation.
    LibRaw flip values: 0=none, 3=180, 5=90 CCW, 6=90 CW.
    """
    if flip not in (3, 5, 6):
        return img
    if flip in (5, 6):
        # Check if raw.sizes indicates final output is portrait/landscape opposite of thumb
        w, h = img.size
        raw_w = getattr(raw_sizes, "raw_width", 0) or getattr(raw_sizes, "width", 0)
        raw_h = getattr(raw_sizes, "raw_height", 0) or getattr(raw_sizes, "height", 0)
        if raw_w and raw_h:
            sensor_is_landscape = raw_w >= raw_h
            thumb_is_landscape = w >= h
            if sensor_is_landscape != thumb_is_landscape:
                # Embedded thumb was already rotated by camera
                return img
    if flip == 3:
        return img.rotate(180, expand=True)
    if flip == 5:
        return img.rotate(90, expand=True)
    if flip == 6:
        return img.rotate(-90, expand=True)
    return img


def load_preview_image(
    primary_abs: str | Path,
    preview_abs: str | Path | None = None,
    max_edge: int = PREVIEW_MAX_EDGE,
) -> tuple[Image.Image, int, int, bytes | None]:
    """
    Load a display-ready RGB PIL image quickly.
    For RAW files, extracts the embedded JPEG thumbnail first (ms-level) before
    falling back to half-size LibRaw demosaic.
    Returns (pil_rgb, orig_width, orig_height, embedded_jpeg_bytes_or_none).
    """
    primary_p = Path(primary_abs)
    target_p = Path(preview_abs) if preview_abs else primary_p
    ext = target_p.suffix.lower()
    raw_jpeg_bytes: bytes | None = None

    if ext in IMAGE_EXTENSIONS:
        with open(target_p, "rb") as f:
            data = f.read()
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        orig_w, orig_h = im.size
        if max_edge and max(orig_w, orig_h) > max_edge:
            im.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        return im, orig_w, orig_h, None

    # RAW path via LibRaw / rawpy
    with rawpy.imread(str(primary_p)) as raw:
        flip = getattr(raw.sizes, "flip", 0)
        im: Image.Image | None = None
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                raw_jpeg_bytes = bytes(thumb.data)
                opened = Image.open(io.BytesIO(raw_jpeg_bytes))
                exif_orient = opened.getexif().get(274, 1)
                if exif_orient and exif_orient != 1:
                    im = ImageOps.exif_transpose(opened)
                else:
                    opened.load()
                    im = _apply_libraw_flip_if_needed(opened, flip, raw.sizes)
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                im = Image.fromarray(thumb.data)
                im = _apply_libraw_flip_if_needed(im, flip, raw.sizes)
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            im = None
        except Exception:
            im = None

        if im is None:
            rgb = raw.postprocess(
                half_size=True,
                use_camera_wb=True,
                no_auto_bright=False,
            )
            im = Image.fromarray(rgb)

        if im.mode != "RGB":
            im = im.convert("RGB")
        orig_w, orig_h = im.size
        if max_edge and max(orig_w, orig_h) > max_edge:
            im.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        return im, orig_w, orig_h, raw_jpeg_bytes


def save_thumbnail(pil_img: Image.Image, thumb_path: str | Path, max_edge: int = THUMB_MAX_EDGE) -> None:
    """Save a crisp 480px RGB JPEG thumbnail."""
    thumb_p = Path(thumb_path)
    thumb_p.parent.mkdir(parents=True, exist_ok=True)
    copy = pil_img.copy()
    if max(copy.size) > max_edge:
        copy.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
    if copy.mode != "RGB":
        copy = copy.convert("RGB")
    copy.save(thumb_p, format="JPEG", quality=82, optimize=False)


def _extract_upright_exif_bytes(jpeg_source: Path | bytes | None) -> bytes | None:
    """Extract EXIF bytes with Orientation reset to 1 (since decoded pixels are already upright)."""
    if jpeg_source is None:
        return None
    try:
        if isinstance(jpeg_source, (bytes, bytearray)):
            im = Image.open(io.BytesIO(jpeg_source))
        else:
            with open(jpeg_source, "rb") as f:
                im = Image.open(io.BytesIO(f.read()))
        exif = im.getexif()
        if not exif:
            return None
        exif[274] = 1
        return exif.tobytes()
    except Exception:
        return None


def load_export_image(
    primary_abs: str | Path,
    preview_abs: str | Path | None = None,
    quality_mode: str = "fast",
) -> tuple[Image.Image, bytes | None]:
    """
    Load high-resolution RGB image for retouch export + upright EXIF bytes.
    - quality_mode='raw_full': full-resolution LibRaw demosaic for RAW primaries.
    - quality_mode='fast': full embedded preview or original JPEG/HEIC/PNG up to 4096px.
    """
    primary_p = Path(primary_abs)
    preview_p = Path(preview_abs) if preview_abs else primary_p

    if quality_mode == "raw_full" and primary_p.suffix.lower() in RAW_EXTENSIONS:
        with rawpy.imread(str(primary_p)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=False,
                output_bps=8,
            )
        im = Image.fromarray(rgb)
        if im.mode != "RGB":
            im = im.convert("RGB")
        exif_src: Path | bytes | None = (
            preview_p if preview_p.suffix.lower() in (".jpg", ".jpeg") and preview_p.exists() else None
        )
        return im, _extract_upright_exif_bytes(exif_src)

    im, _, _, raw_jpeg = load_preview_image(primary_p, preview_p, max_edge=4096)
    exif_src = (
        preview_p
        if preview_p.suffix.lower() in (".jpg", ".jpeg") and preview_p.exists()
        else raw_jpeg
    )
    return im, _extract_upright_exif_bytes(exif_src)
