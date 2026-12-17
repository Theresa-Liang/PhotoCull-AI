"""Tests for offline AI Retouch Engine, Presets, Beauty Masking, and Multi-Process Export."""

from __future__ import annotations

import io
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.raw_loader import discover_photo_units
from app.retouch_engine import COLOR_PRESETS, ONE_CLICK_MODES, apply_retouch
from app.scanner import PROJECT_MANAGER
from tests.test_pipeline import _make_textured_image, _save_with_exif


def _synthetic_478_landmarks() -> np.ndarray:
    """Create a realistic normalized (478, 2) face landmark array centered in [0.3..0.7]."""
    rng = np.random.default_rng(7)
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[:, 0] = rng.uniform(0.35, 0.65, size=478)
    lm[:, 1] = rng.uniform(0.25, 0.75, size=478)
    # Place key midline & contour points cleanly
    lm[6] = [0.50, 0.42]
    lm[152] = [0.50, 0.76]
    # Left/right eye regions
    for idx in (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246):
        lm[idx] = [0.42 + rng.uniform(-0.02, 0.02), 0.44 + rng.uniform(-0.01, 0.01)]
    for idx in (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398):
        lm[idx] = [0.58 + rng.uniform(-0.02, 0.02), 0.44 + rng.uniform(-0.01, 0.01)]
    return lm


def test_retouch_presets_auto_tone_and_beauty() -> None:
    img = _make_textured_image(12, (115, 85, 70))

    # 1. Verify all 8+ presets run cleanly and bw_leica at 100% produces grayscale RGB
    for p in COLOR_PRESETS:
        out, stats = apply_retouch(
            img,
            recipe={"preset": p["id"], "preset_strength": 100, "auto_tone": True, "auto_wb": True},
            cached_landmarks=[],
        )
        assert out.size == img.size
        assert out.mode == "RGB"
        if p["id"] == "bw_leica":
            arr = np.asarray(out)
            assert np.allclose(arr[:, :, 0], arr[:, :, 1], atol=1)
            assert np.allclose(arr[:, :, 1], arr[:, :, 2], atol=1)

    # 2. Verify full portrait beauty pipeline with landmarks runs cleanly and preserves dimensions
    lm = _synthetic_478_landmarks()
    out_beauty, stats_b = apply_retouch(
        img,
        recipe=ONE_CLICK_MODES["auto_p"]["recipe"],
        cached_landmarks=[lm],
    )
    assert out_beauty.size == img.size
    assert stats_b["faces_retouched"] == 1


def test_retouch_api_preview_apply_all_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PHOTOCULL_DATA_DIR", str(tmp_path / "cache"))
    root = tmp_path / "精修测试项目"
    sub = root / "婚礼外景"
    sub.mkdir(parents=True)

    t0 = datetime(2026, 12, 17, 17, 0, 0)
    _save_with_exif(_make_textured_image(91, (45, 75, 115)), root / "R001.JPG", t0, "10")
    _save_with_exif(_make_textured_image(92, (140, 85, 50)), sub / "R002.JPG", t0, "50")

    try:
        client = TestClient(app)
        presets_res = client.get("/api/retouch/presets")
        assert presets_res.status_code == 200
        assert len(presets_res.json()["presets"]) == 9
        assert "auto_p" in presets_res.json()["one_click_modes"]

        assert (
            client.post(
                "/api/scan/start",
                json={"root_dir": str(root), "recursive": True, "keep_per_group": 2},
            ).status_code
            == 200
        )
        while True:
            st = client.get("/api/scan/status").json()
            if st["status"] != "running":
                break
            time.sleep(0.15)
        assert st["status"] == "completed"

        photos = client.get("/api/photos?filter=keep").json()["photos"]
        assert len(photos) == 2

        recipe = ONE_CLICK_MODES["auto_p"]["recipe"]
        prev = client.post(
            "/api/retouch/preview",
            json={"photo_id": photos[0]["id"], "recipe": recipe},
        )
        assert prev.status_code == 200
        assert prev.headers["content-type"] == "image/jpeg"
        with Image.open(io.BytesIO(prev.content)) as im:
            assert im.size == (640, 480)

        save_res = client.post(
            "/api/retouch/save",
            json={"photo_id": photos[0]["id"], "recipe": recipe},
        )
        assert save_res.status_code == 200

        apply_all = client.post("/api/retouch/apply-all", json={"recipe": recipe})
        assert apply_all.status_code == 200
        assert apply_all.json()["updated_count"] == 2

        exp_start = client.post(
            "/api/retouch/export/start",
            json={"recipe": recipe, "quality_mode": "fast"},
        )
        assert exp_start.status_code == 200

        exp_st = {}
        for _ in range(120):
            exp_st = client.get("/api/retouch/export/status").json()
            if exp_st["status"] != "running":
                break
            time.sleep(0.2)
        assert exp_st["status"] == "completed", exp_st
        assert exp_st["processed"] == 2 and exp_st["failed"] == 0

        out1 = root / "_AI精修成片" / "R001.jpg"
        out2 = root / "_AI精修成片" / "婚礼外景" / "R002.jpg"
        assert out1.exists() and out2.exists()
        with Image.open(out1) as im1:
            assert im1.size == (640, 480)

        # Crucial: re-scanning root skips _AI精修成片
        discovered = discover_photo_units(root, recursive=True)
        assert len(discovered) == 2
    finally:
        if PROJECT_MANAGER._db is not None:
            PROJECT_MANAGER._db.close()
            PROJECT_MANAGER._db = None
            PROJECT_MANAGER._root_dir = None
