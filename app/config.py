"""Configuration constants, extensions, and path helpers for PhotoCull AI."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> Path:
    """Return directory holding bundled read-only assets (models, web, icons)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


ROOT_DIR = get_bundle_dir()
MODELS_DIR = ROOT_DIR / "models"
WEB_DIR = ROOT_DIR / "web"

FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"
IMAGE_EMBEDDER_MODEL = MODELS_DIR / "mobilenet_v3_small.tflite"

RAW_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".arw",
        ".cr2",
        ".cr3",
        ".nef",
        ".nrw",
        ".raf",
        ".dng",
        ".orf",
        ".rw2",
        ".pef",
        ".srw",
        ".3fr",
        ".iiq",
        ".rwl",
        ".sr2",
        ".srf",
    }
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".tif",
        ".tiff",
        ".heic",
        ".heif",
        ".hif",
        ".bmp",
    }
)

SIDECAR_EXTENSIONS: frozenset[str] = frozenset({".xmp", ".dop", ".pp3"})

ALL_PHOTO_EXTENSIONS: frozenset[str] = RAW_EXTENSIONS | IMAGE_EXTENSIONS

SKIP_DIRS: frozenset[str] = frozenset(
    {
        "_待删除",
        "_ai精修成片",
        ".photocull_cache",
        "$recycle.bin",
        "system volume information",
        ".git",
        "__pycache__",
        ".venv",
    }
)

STAGING_DIR_NAME = "_待删除"
EXPORT_DIR_NAME = "_AI精修成片"
OPERATIONS_MANIFEST_NAME = "_操作记录.json"

DEFAULT_PORT = 18765
PREVIEW_MAX_EDGE = 2400
THUMB_MAX_EDGE = 480


def get_app_data_dir() -> Path:
    """Return the per-user PhotoCullAI data directory under %LOCALAPPDATA%."""
    override = os.environ.get("PHOTOCULL_DATA_DIR")
    if override:
        base = Path(override)
    else:
        local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        base = Path(local_app_data) / "PhotoCullAI"
    base.mkdir(parents=True, exist_ok=True)
    return base


def normalize_folder_path(folder_path: str | Path) -> str:
    """Normalize a folder path consistently across Windows drive/case variations."""
    resolved = Path(folder_path).expanduser().resolve()
    return os.path.normcase(str(resolved))


def get_project_cache_dir(folder_path: str | Path) -> Path:
    """Return the isolated cache directory for a specific photo folder."""
    norm = normalize_folder_path(folder_path)
    folder_hash = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]
    cache_dir = get_app_data_dir() / "cache" / folder_hash
    (cache_dir / "thumbs").mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_recent_folders_path() -> Path:
    """Return path to global recent folders registry JSON."""
    return get_app_data_dir() / "recent_folders.json"
