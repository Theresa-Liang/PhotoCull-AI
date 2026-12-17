"""End-to-end tests for PhotoCull AI discovery, MediaPipe multiprocessing, clustering, and safe staging."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from app.main import app
from app.raw_loader import discover_photo_units, extract_exif_metadata
from app.scanner import PROJECT_MANAGER


def _make_textured_image(seed: int, palette: tuple[int, int, int], blur: float = 0.0, overexpose: bool = False) -> Image.Image:
    """Create a synthetic textured image with distinct composition and optional blur/overexposure."""
    rng = np.random.default_rng(seed)
    w, h = 640, 480
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:, :] = palette

    # Add deterministic rich high-frequency geometric & texture detail
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    for i in range(45):
        x1 = int(rng.integers(20, w - 80))
        y1 = int(rng.integers(20, h - 80))
        x2 = x1 + int(rng.integers(15, 70))
        y2 = y1 + int(rng.integers(15, 70))
        color = tuple(int(c) for c in rng.integers(30, 240, size=3))
        if i % 2 == 0:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        else:
            draw.line([x1, y1, x2, y2], fill=color, width=3)

    # Crisp text pattern for focus sharpness measurement
    draw.text((40, 40), f"PHOTO CULL TEST #{seed}", fill=(255, 255, 255))

    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    if overexpose:
        arr = np.asarray(img, dtype=np.float32)
        arr = np.clip(arr * 1.45 + 75.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    return img


def _save_with_exif(img: Image.Image, path: Path, dt: datetime, subsec: str = "10") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    dt_str = dt.strftime("%Y:%m:%d %H:%M:%S")
    exif[36867] = dt_str  # DateTimeOriginal
    exif[306] = dt_str    # DateTime
    exif[37521] = subsec  # SubSecTimeOriginal
    img.save(path, format="JPEG", quality=92, exif=exif)


@pytest.fixture()
def demo_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache_dir = tmp_path / "app_cache"
    monkeypatch.setenv("PHOTOCULL_DATA_DIR", str(cache_dir))

    photo_root = tmp_path / "活动照片_测试"
    photo_root.mkdir(parents=True)

    t0 = datetime(2026, 12, 17, 10, 0, 0)

    # Burst 1 (3 shots in root, 0.2s apart, cool blue studio scene)
    _save_with_exif(_make_textured_image(101, (25, 55, 110)), photo_root / "IMG_0001.JPG", t0, "10")
    (photo_root / "IMG_0001.ARW").write_bytes(b"RAW_PLACEHOLDER_1" * 100)
    (photo_root / "IMG_0001.XMP").write_text("<x:xmpmeta/>", encoding="utf-8")

    _save_with_exif(_make_textured_image(101, (28, 58, 112)), photo_root / "IMG_0002.JPG", t0, "30")
    (photo_root / "IMG_0002.ARW").write_bytes(b"RAW_PLACEHOLDER_2" * 100)

    _save_with_exif(_make_textured_image(101, (25, 55, 110), blur=5.5), photo_root / "IMG_0003.JPG", t0, "50")
    (photo_root / "IMG_0003.ARW").write_bytes(b"RAW_PLACEHOLDER_3" * 100)

    # Burst 2 (3 shots in subfolder, 180s later, warm orange banquet scene)
    t1 = t0 + timedelta(seconds=180)
    sub_dir = photo_root / "内场敬酒"
    _save_with_exif(_make_textured_image(202, (140, 65, 25)), sub_dir / "IMG_0004.JPG", t1, "10")
    _save_with_exif(_make_textured_image(202, (140, 65, 25), overexpose=True), sub_dir / "IMG_0005.JPG", t1, "40")
    _save_with_exif(_make_textured_image(202, (140, 65, 25), blur=6.0), sub_dir / "IMG_0006.JPG", t1, "70")

    # Singleton (1 shot, 420s later, green outdoor scene)
    t2 = t0 + timedelta(seconds=420)
    _save_with_exif(_make_textured_image(303, (30, 120, 55)), photo_root / "IMG_0007.JPG", t2, "00")

    yield photo_root

    # Ensure DB connection closed cleanly before tmp_path cleanup
    if PROJECT_MANAGER._db is not None:
        PROJECT_MANAGER._db.close()
        PROJECT_MANAGER._db = None
        PROJECT_MANAGER._root_dir = None


def test_discovery_pairing_and_exif(demo_workspace: Path) -> None:
    units = discover_photo_units(demo_workspace, recursive=True)
    assert len(units) == 7

    u1 = next(u for u in units if u["stem"] == "IMG_0001")
    assert u1["primary_rel_path"] == "IMG_0001.ARW"
    assert u1["preview_rel_path"] == "IMG_0001.JPG"
    assert u1["format_label"] == "ARW + JPG"
    assert len(u1["associated_files"]) == 3

    exif1 = extract_exif_metadata(
        demo_workspace / u1["primary_rel_path"],
        demo_workspace / u1["preview_rel_path"],
    )
    u2 = next(u for u in units if u["stem"] == "IMG_0002")
    exif2 = extract_exif_metadata(
        demo_workspace / u2["primary_rel_path"],
        demo_workspace / u2["preview_rel_path"],
    )
    assert exif1["has_exif_time"] == 1
    assert exif2["capture_ts"] > exif1["capture_ts"]


def test_full_pipeline_api_and_safe_staging(demo_workspace: Path) -> None:
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200

    # 1. Start scan (uses ProcessPoolExecutor + MediaPipe models)
    r = client.post(
        "/api/scan/start",
        json={
            "root_dir": str(demo_workspace),
            "recursive": True,
            "keep_per_group": 2,
            "similarity_threshold": 0.72,
            "time_window_sec": 90.0,
            "mode": "hybrid",
        },
    )
    assert r.status_code == 200

    deadline = time.time() + 60.0
    status = {}
    while time.time() < deadline:
        status = client.get("/api/scan/status").json()
        if status["status"] != "running":
            break
        time.sleep(0.25)

    assert status["status"] == "completed", f"Scan failed: {status}"
    assert status["total"] == 7
    assert status["failed"] == 0

    summary = client.get("/api/project/summary").json()
    assert summary["loaded"] is True
    assert summary["active_photos"] == 7
    assert summary["total_groups"] == 3
    assert summary["multi_groups"] == 2
    assert summary["singleton_groups"] == 1
    assert summary["keep_count"] == 5  # 2 + 2 + 1
    assert summary["reject_count"] == 2

    # 2. Verify blur photo ranked last and rejected in Burst 1
    groups = client.get("/api/groups?filter=all").json()["groups"]
    assert len(groups) == 3

    b1_photos = client.get(f"/api/groups/{groups[0]['group_id']}?sort=rank").json()["photos"]
    assert [p["stem"] for p in b1_photos][-1] == "IMG_0003"
    assert b1_photos[-1]["decision"] == "reject"
    assert "糊片" in b1_photos[-1]["tags"]

    # Thumb & preview endpoints serve valid JPEGs
    t_resp = client.get(f"/api/photo/{b1_photos[0]['id']}/thumb")
    assert t_resp.status_code == 200
    assert t_resp.headers["content-type"] == "image/jpeg"
    p_resp = client.get(f"/api/photo/{b1_photos[0]['id']}/preview?size=medium")
    assert p_resp.status_code == 200

    # 3. Incremental re-scan hits 100% cache
    r2 = client.post(
        "/api/scan/start",
        json={"root_dir": str(demo_workspace), "keep_per_group": 2, "similarity_threshold": 0.72},
    )
    assert r2.status_code == 200
    while True:
        s2 = client.get("/api/scan/status").json()
        if s2["status"] != "running":
            break
        time.sleep(0.15)
    assert s2["status"] == "completed"
    assert s2["cached"] == 7

    # 4. Manual lock preserved across /api/regroup
    blur_id = b1_photos[-1]["id"]
    dec = client.post(
        "/api/photo/decision",
        json={"photo_ids": [blur_id], "decision": "keep", "lock": True},
    ).json()
    assert dec["summary"]["keep_count"] == 6

    reg = client.post(
        "/api/regroup",
        json={
            "keep_per_group": 1,
            "similarity_threshold": 0.72,
            "time_window_sec": 90.0,
            "mode": "hybrid",
            "reset_locks": False,
        },
    ).json()
    assert reg["ok"] is True
    b1_after = client.get(f"/api/groups/{groups[0]['group_id']}?sort=rank").json()["photos"]
    locked_blur = next(p for p in b1_after if p["id"] == blur_id)
    assert locked_blur["decision"] == "keep"
    assert locked_blur["user_locked"] == 1

    # Reset locks cleanly with keep_per_group=2
    client.post(
        "/api/regroup",
        json={
            "keep_per_group": 2,
            "similarity_threshold": 0.72,
            "time_window_sec": 90.0,
            "mode": "hybrid",
            "reset_locks": True,
        },
    )

    # 5. Export XMP ratings
    xmp_res = client.post("/api/export-xmp").json()
    assert xmp_res["exported"] == 7
    assert 'xmp:Rating="1"' in (demo_workspace / "IMG_0003.xmp").read_text(encoding="utf-8")
    assert 'xmp:Rating="5"' in (demo_workspace / "IMG_0001.XMP").read_text(encoding="utf-8")

    # 6. Safe move to _待删除 (moves paired ARW+JPG+XMP and preserves subfolder) & restore
    mv_res = client.post("/api/staging/move").json()
    assert mv_res["moved_photos"] == 2
    assert not (demo_workspace / "IMG_0003.ARW").exists()
    assert not (demo_workspace / "IMG_0003.JPG").exists()
    assert not (demo_workspace / "IMG_0003.xmp").exists()
    assert (demo_workspace / "_待删除" / "IMG_0003.ARW").exists()
    assert (demo_workspace / "_待删除" / "IMG_0003.JPG").exists()
    assert (demo_workspace / "_待删除" / "IMG_0003.xmp").exists()
    assert (demo_workspace / "_待删除" / "_操作记录.json").exists()

    stg_status = client.get("/api/staging/status").json()
    assert stg_status["staged_photos"] == 2

    rst_res = client.post("/api/staging/restore", json={"batch_id": mv_res["batch_id"]}).json()
    assert rst_res["restored_photos"] == 2
    assert (demo_workspace / "IMG_0003.ARW").exists()
    assert (demo_workspace / "IMG_0003.JPG").exists()
    assert (demo_workspace / "IMG_0003.xmp").exists()


def test_visual_clustering_and_blink_ranking() -> None:
    from app.grouper import cluster_and_score, score_and_select_group

    vec_a = np.zeros(1024, dtype=np.float32)
    vec_a[0] = 1.0
    vec_b = np.zeros(1024, dtype=np.float32)
    vec_b[1] = 1.0
    hist_a = np.zeros(48, dtype=np.float32)
    hist_a[0] = 1.0
    hist_b = np.zeros(48, dtype=np.float32)
    hist_b[1] = 1.0

    # Two identical scenes separated by 900 seconds (>90s time window) should merge in visual mode
    photos = [
        {
            "id": 1,
            "primary_rel_path": "a.jpg",
            "file_size": 1000,
            "capture_ts": 1000.0,
            "embedding": vec_a.astype(np.float16).tobytes(),
            "dhash": "0000000000000000",
            "color_hist": hist_a.astype(np.float16).tobytes(),
            "raw_sharpness": 24.0,
            "blink_status": "open",
            "primary_face_count": 1,
            "smile_score": 0.6,
            "exposure_score": 90.0,
            "overexposed_pct": 0.0,
            "underexposed_pct": 0.0,
            "mean_luma": 128.0,
            "decision": "keep",
            "user_locked": 0,
        },
        {
            "id": 2,
            "primary_rel_path": "b.jpg",
            "file_size": 1000,
            "capture_ts": 1900.0,
            "embedding": vec_a.astype(np.float16).tobytes(),
            "dhash": "0000000000000000",
            "color_hist": hist_a.astype(np.float16).tobytes(),
            "raw_sharpness": 22.0,
            "blink_status": "open",
            "primary_face_count": 1,
            "smile_score": 0.4,
            "exposure_score": 90.0,
            "overexposed_pct": 0.0,
            "underexposed_pct": 0.0,
            "mean_luma": 128.0,
            "decision": "keep",
            "user_locked": 0,
        },
        {
            "id": 3,
            "primary_rel_path": "c.jpg",
            "file_size": 1000,
            "capture_ts": 1002.0,
            "embedding": vec_b.astype(np.float16).tobytes(),
            "dhash": "ffffffffffffffff",
            "color_hist": hist_b.astype(np.float16).tobytes(),
            "raw_sharpness": 25.0,
            "blink_status": "no_face",
            "primary_face_count": 0,
            "smile_score": 0.0,
            "exposure_score": 90.0,
            "overexposed_pct": 0.0,
            "underexposed_pct": 0.0,
            "mean_luma": 128.0,
            "decision": "keep",
            "user_locked": 0,
        },
    ]

    updates, groups = cluster_and_score(
        photos, keep_per_group=1, similarity_threshold=0.80, mode="visual"
    )
    assert len(groups) == 2
    by_id = {u["id"]: u for u in updates}
    assert by_id[1]["group_id"] == by_id[2]["group_id"]
    assert by_id[3]["group_id"] != by_id[1]["group_id"]

    # Portrait blink ranking: open-eye sharp shot beats closed-eye shot
    portrait_pair = [
        {
            "id": 10,
            "emb": vec_a,
            "dhash_int": 0,
            "hist": hist_a,
            "raw_sharpness": 25.0,
            "blink_status": "closed",
            "primary_face_count": 1,
            "smile_score": 0.5,
            "exposure_score": 90.0,
            "overexposed_pct": 0.0,
            "underexposed_pct": 0.0,
            "mean_luma": 125.0,
            "decision": "keep",
            "user_locked": 0,
        },
        {
            "id": 11,
            "emb": vec_a,
            "dhash_int": 0,
            "hist": hist_a,
            "raw_sharpness": 24.5,
            "blink_status": "open",
            "primary_face_count": 1,
            "smile_score": 0.5,
            "exposure_score": 90.0,
            "overexposed_pct": 0.0,
            "underexposed_pct": 0.0,
            "mean_luma": 125.0,
            "decision": "keep",
            "user_locked": 0,
        },
    ]
    ranked = score_and_select_group(portrait_pair, keep_per_group=1, respect_locks=False)
    assert ranked[0]["id"] == 11
    assert ranked[0]["decision"] == "keep"
    assert ranked[1]["id"] == 10
    assert ranked[1]["decision"] == "reject"
    assert "闭眼" in ranked[1]["tags"]
    assert ranked[0]["ai_score"] > ranked[1]["ai_score"]


def test_max_group_size_cap_and_manual_weight_and_readonly_move(demo_workspace: Path) -> None:
    from app.grouper import cluster_and_score

    # 1. Verify max_group_size splits a 15-photo identical burst into <= 6 per group
    vec = np.zeros(1024, dtype=np.float32)
    vec[0] = 1.0
    hist = np.zeros(48, dtype=np.float32)
    hist[0] = 1.0
    burst_15 = [
        {
            "id": i,
            "primary_rel_path": f"burst_{i:02d}.jpg",
            "file_size": 1000,
            "capture_ts": 1000.0 + i * 0.2,
            "embedding": vec.astype(np.float16).tobytes(),
            "dhash": "0000000000000000",
            "color_hist": hist.astype(np.float16).tobytes(),
            "raw_sharpness": 20.0 + (i % 5),
            "blink_status": "no_face",
            "primary_face_count": 0,
            "smile_score": 0.0,
            "exposure_score": 88.0,
            "overexposed_pct": 0.0,
            "underexposed_pct": 0.0,
            "mean_luma": 128.0,
            "decision": "keep",
            "user_locked": 0,
            "manual_weight": 0.0,
        }
        for i in range(1, 16)
    ]
    _, grp_rows = cluster_and_score(
        burst_15, keep_per_group=2, similarity_threshold=0.78, max_group_size=6
    )
    assert [g["photo_count"] for g in grp_rows] == [6, 6, 3]

    # 2. Verify POST /api/photo/weight, custom weights, and read-only file move via TestClient
    client = TestClient(app)
    r = client.post(
        "/api/scan/start",
        json={
            "root_dir": str(demo_workspace),
            "recursive": True,
            "keep_per_group": 1,
            "similarity_threshold": 0.72,
            "max_group_size": 10,
            "weights": {"focus": 75, "eye": 0, "smile": 0, "exposure": 25},
        },
    )
    assert r.status_code == 200
    while True:
        st = client.get("/api/scan/status").json()
        if st["status"] != "running":
            break
        time.sleep(0.15)
    assert st["status"] == "completed"

    groups = client.get("/api/groups?filter=all").json()["groups"]
    g0_id = groups[0]["group_id"]
    g0_photos = client.get(f"/api/groups/{g0_id}?sort=rank").json()["photos"]
    worst_id = g0_photos[-1]["id"]

    # Boost the worst photo by +30 -> must promote it to #1 with 人工 +30 tag and keep decision
    w_res = client.post(
        "/api/photo/weight",
        json={"photo_id": worst_id, "manual_weight": 30, "auto_decision": True},
    )
    assert w_res.status_code == 200
    updated_photos = w_res.json()["photos"]
    boosted = next(p for p in updated_photos if p["id"] == worst_id)
    assert boosted["ai_rank"] == 1
    assert boosted["decision"] == "keep"
    assert boosted["manual_weight"] == 30.0
    assert "人工 +30" in boosted["tags"]

    # Make a rejected file read-only on disk before staging move
    rejected_photo = next(p for p in updated_photos if p["decision"] == "reject")
    ro_file = demo_workspace / rejected_photo["primary_rel_path"]
    os.chmod(ro_file, 0o444)

    mv = client.post("/api/staging/move").json()
    assert mv["moved_photos"] >= 1
    assert mv["failed_count"] == 0
    assert not ro_file.exists()
    assert (demo_workspace / "_待删除" / rejected_photo["primary_rel_path"]).exists()

    # Restore cleanly
    rst = client.post("/api/staging/restore", json={"batch_id": mv["batch_id"]}).json()
    assert rst["restored_photos"] == mv["moved_photos"]
    assert ro_file.exists()


