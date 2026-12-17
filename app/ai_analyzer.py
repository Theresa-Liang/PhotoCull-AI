"""Offline AI feature extraction: MediaPipe FaceLandmarker, ImageEmbedder, Focus & Exposure."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

from app.config import FACE_LANDMARKER_MODEL, IMAGE_EMBEDDER_MODEL

logger = logging.getLogger(__name__)

# MediaPipe 478-point face mesh eye contours
_LEFT_EYE_IDX = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_RIGHT_EYE_IDX = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)

# Worker-process singletons (initialized lazily inside each spawned process)
_FACE_LANDMARKER: mp_vision.FaceLandmarker | None = None
_IMAGE_EMBEDDER: mp_vision.ImageEmbedder | None = None


def _ensure_models() -> tuple[mp_vision.FaceLandmarker, mp_vision.ImageEmbedder]:
    global _FACE_LANDMARKER, _IMAGE_EMBEDDER
    if _FACE_LANDMARKER is None:
        if not FACE_LANDMARKER_MODEL.exists():
            raise FileNotFoundError(f"缺少人脸模型文件: {FACE_LANDMARKER_MODEL}")
        # Read via buffer so non-ASCII Windows paths work reliably in MediaPipe C++
        face_bytes = Path(FACE_LANDMARKER_MODEL).read_bytes()
        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=face_bytes),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=12,
            min_face_detection_confidence=0.30,
            min_face_presence_confidence=0.30,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        _FACE_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(face_opts)

    if _IMAGE_EMBEDDER is None:
        if not IMAGE_EMBEDDER_MODEL.exists():
            raise FileNotFoundError(f"缺少图像向量模型文件: {IMAGE_EMBEDDER_MODEL}")
        emb_bytes = Path(IMAGE_EMBEDDER_MODEL).read_bytes()
        emb_opts = mp_vision.ImageEmbedderOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=emb_bytes),
            running_mode=mp_vision.RunningMode.IMAGE,
            l2_normalize=True,
            quantize=False,
        )
        _IMAGE_EMBEDDER = mp_vision.ImageEmbedder.create_from_options(emb_opts)

    return _FACE_LANDMARKER, _IMAGE_EMBEDDER


def _compute_dhash(pil_img: Image.Image) -> str:
    """Compute 64-bit horizontal difference hash as a 16-char hex string."""
    gray = pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


def _compute_spatial_lab_hist(rgb_small: np.ndarray) -> bytes:
    """Compute 2x2 spatial grid x 12-bin Lab color histogram (48 float16 values)."""
    lab = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2LAB)
    h, w, _ = lab.shape
    my, mx = h // 2, w // 2
    quads = (
        lab[:my, :mx],
        lab[:my, mx:],
        lab[my:, :mx],
        lab[my:, mx:],
    )
    feats: list[np.ndarray] = []
    for q in quads:
        if q.size == 0:
            feats.append(np.zeros(12, dtype=np.float32))
            continue
        hl = cv2.calcHist([q], [0], None, [4], [0, 256]).flatten()
        ha = cv2.calcHist([q], [1], None, [4], [0, 256]).flatten()
        hb = cv2.calcHist([q], [2], None, [4], [0, 256]).flatten()
        feats.append(np.concatenate([hl, ha, hb]).astype(np.float32))
    vec = np.concatenate(feats)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return vec.astype(np.float16).tobytes()


def _roi_sharpness(gray_denoised: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    """Compute denoised Tenengrad + Laplacian focus sharpness inside pixel bounds."""
    h, w = gray_denoised.shape
    cx1 = max(0, min(w - 1, x1))
    cy1 = max(0, min(h - 1, y1))
    cx2 = max(cx1 + 1, min(w, x2))
    cy2 = max(cy1 + 1, min(h, y2))
    roi = gray_denoised[cy1:cy2, cx1:cx2]
    if roi.shape[0] < 6 or roi.shape[1] < 6:
        return 0.0
    # Normalize ROI size slightly if huge so extreme resolutions don't skew excessively
    if max(roi.shape) > 360:
        scale = 360.0 / max(roi.shape)
        roi = cv2.resize(
            roi,
            (max(8, int(roi.shape[1] * scale)), max(8, int(roi.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    lap = cv2.Laplacian(roi, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap))
    return math.sqrt(max(0.0, tenengrad)) * 0.70 + math.sqrt(max(0.0, lap_var)) * 0.30


def _salient_grid_sharpness(gray_denoised: np.ndarray) -> float:
    """Fallback sharpness for non-portrait scenes: top-25% sharpest patches in a 5x5 grid."""
    h, w = gray_denoised.shape
    scores: list[float] = []
    rows, cols = 5, 5
    for r in range(rows):
        for c in range(cols):
            y1 = int(r * h / rows)
            y2 = int((r + 1) * h / rows)
            x1 = int(c * w / cols)
            x2 = int((c + 1) * w / cols)
            s = _roi_sharpness(gray_denoised, x1, y1, x2, y2)
            if s > 0:
                scores.append(s)
    if not scores:
        return 0.0
    scores.sort(reverse=True)
    top_k = max(1, len(scores) // 4)
    return float(sum(scores[:top_k]) / top_k)


def _compute_exposure(rgb_small: np.ndarray) -> tuple[float, float, float, float]:
    """Compute exposure metrics from a small RGB numpy array."""
    luma = (
        0.299 * rgb_small[:, :, 0].astype(np.float32)
        + 0.587 * rgb_small[:, :, 1].astype(np.float32)
        + 0.114 * rgb_small[:, :, 2].astype(np.float32)
    )
    total = float(luma.size) or 1.0
    over_pct = float(np.sum(luma >= 253.0) / total * 100.0)
    under_pct = float(np.sum(luma <= 3.0) / total * 100.0)
    mean_luma = float(np.mean(luma))

    # Ideal midtone around 90..165; penalize heavy clipping
    clip_penalty = min(55.0, over_pct * 2.2 + under_pct * 1.6)
    luma_dist = max(0.0, abs(mean_luma - 126.0) - 38.0) * 0.48
    score = max(5.0, min(100.0, 96.0 - clip_penalty - luma_dist))
    return over_pct, under_pct, mean_luma, score


def _classify_blink(blink_left: float, blink_right: float) -> str:
    avg_b = (blink_left + blink_right) * 0.5
    max_b = max(blink_left, blink_right)
    if avg_b >= 0.48 or max_b >= 0.62:
        return "closed"
    if avg_b >= 0.32 or max_b >= 0.45:
        return "half"
    return "open"


def analyze_image(pil_img: Image.Image) -> dict[str, Any]:
    """Run offline AI embedding, face/blink/smile analysis, sharpness, and exposure."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    face_landmarker, image_embedder = _ensure_models()
    w, h = pil_img.size

    # 1. Image Embedding (224x224) + Spatial Lab Histogram + dHash
    pil_224 = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
    arr_224 = np.ascontiguousarray(np.asarray(pil_224, dtype=np.uint8))
    mp_emb_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr_224)
    emb_res = image_embedder.embed(mp_emb_img)
    emb_vec = np.asarray(emb_res.embeddings[0].embedding, dtype=np.float32)
    emb_norm = float(np.linalg.norm(emb_vec))
    if emb_norm > 1e-8:
        emb_vec = emb_vec / emb_norm
    emb_bytes = emb_vec.astype(np.float16).tobytes()

    dhash = _compute_dhash(pil_img)
    color_hist_bytes = _compute_spatial_lab_hist(arr_224)

    # 2. Exposure metrics
    over_pct, under_pct, mean_luma, exposure_score = _compute_exposure(arr_224)

    # 3. High-res denoised grayscale for accurate focus sharpness
    rgb_hi = np.asarray(pil_img, dtype=np.uint8)
    gray_hi = cv2.cvtColor(rgb_hi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Mild Gaussian denoise suppresses high-ISO sensor grain without erasing true lens focus
    gray_denoised = cv2.GaussianBlur(gray_hi, (0, 0), sigmaX=0.6)

    # 4. FaceLandmarker on <=1280px copy for speed, mapped to high-res coords
    if max(w, h) > 1280:
        face_copy = pil_img.copy()
        face_copy.thumbnail((1280, 1280), Image.Resampling.BILINEAR)
        arr_face = np.ascontiguousarray(np.asarray(face_copy, dtype=np.uint8))
    else:
        arr_face = np.ascontiguousarray(rgb_hi)

    mp_face_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr_face)
    face_res = face_landmarker.detect(mp_face_img)

    raw_faces: list[dict[str, Any]] = []
    if face_res.face_landmarks:
        for idx, lm_list in enumerate(face_res.face_landmarks):
            xs = [float(lm.x) for lm in lm_list]
            ys = [float(lm.y) for lm in lm_list]
            fx1 = max(0.0, min(1.0, min(xs)))
            fy1 = max(0.0, min(1.0, min(ys)))
            fx2 = max(0.0, min(1.0, max(xs)))
            fy2 = max(0.0, min(1.0, max(ys)))
            fw = max(0.001, fx2 - fx1)
            fh = max(0.001, fy2 - fy1)

            # Expand face bbox slightly for crop framing
            pad_x = fw * 0.14
            pad_y = fh * 0.16
            bx1 = max(0.0, fx1 - pad_x)
            by1 = max(0.0, fy1 - pad_y)
            bx2 = min(1.0, fx2 + pad_x)
            by2 = min(1.0, fy2 + pad_y)

            # Eye ROIs expanded 35%
            def _eye_box(indices: tuple[int, ...]) -> tuple[int, int, int, int]:
                exs = [float(lm_list[i].x) for i in indices]
                eys = [float(lm_list[i].y) for i in indices]
                ex1, ex2 = min(exs), max(exs)
                ey1, ey2 = min(eys), max(eys)
                ew = max(0.005, ex2 - ex1)
                eh = max(0.005, ey2 - ey1)
                px = ew * 0.35
                py = max(eh * 0.55, ew * 0.25)
                return (
                    int((ex1 - px) * w),
                    int((ey1 - py) * h),
                    int((ex2 + px) * w),
                    int((ey2 + py) * h),
                )

            le_box = _eye_box(_LEFT_EYE_IDX)
            re_box = _eye_box(_RIGHT_EYE_IDX)
            le_sharp = _roi_sharpness(gray_denoised, *le_box)
            re_sharp = _roi_sharpness(gray_denoised, *re_box)
            eye_sharp = (le_sharp + re_sharp) * 0.5 if (le_sharp > 0 and re_sharp > 0) else max(le_sharp, re_sharp)

            face_sharp = _roi_sharpness(
                gray_denoised,
                int(fx1 * w),
                int(fy1 * h),
                int(fx2 * w),
                int(fy2 * h),
            )
            combined_face_sharp = eye_sharp * 0.65 + face_sharp * 0.35 if eye_sharp > 0 else face_sharp

            bs_map: dict[str, float] = {}
            if face_res.face_blendshapes and idx < len(face_res.face_blendshapes):
                for cat in face_res.face_blendshapes[idx]:
                    bs_map[cat.category_name] = float(cat.score)

            blink_l = bs_map.get("eyeBlinkLeft", 0.0)
            blink_r = bs_map.get("eyeBlinkRight", 0.0)
            smile = (bs_map.get("mouthSmileLeft", 0.0) + bs_map.get("mouthSmileRight", 0.0)) * 0.5
            jaw_open = bs_map.get("jawOpen", 0.0)
            blink_state = _classify_blink(blink_l, blink_r)

            raw_faces.append(
                {
                    "face_idx": idx,
                    "bbox": [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)],
                    "width_norm": round(fw, 4),
                    "area_ratio": round(fw * fh, 5),
                    "blink_left": round(blink_l, 3),
                    "blink_right": round(blink_r, 3),
                    "blink_status": blink_state,
                    "smile_score": round(smile, 3),
                    "jaw_open": round(jaw_open, 3),
                    "sharpness": round(combined_face_sharp, 3),
                    "is_primary": True,
                }
            )

    if raw_faces:
        max_fw = max(f["width_norm"] for f in raw_faces)
        for f in raw_faces:
            f["is_primary"] = len(raw_faces) == 1 or f["width_norm"] >= 0.22 * max_fw
        primary_faces = [f for f in raw_faces if f["is_primary"]]
        if not primary_faces:
            primary_faces = raw_faces

        # Overall blink status across primary subjects
        states = {f["blink_status"] for f in primary_faces}
        if "closed" in states:
            overall_blink = "closed"
        elif "half" in states:
            overall_blink = "half"
        else:
            overall_blink = "open"

        overall_smile = max(f["smile_score"] for f in primary_faces)
        total_area = sum(max(1e-5, f["area_ratio"]) for f in primary_faces)
        raw_sharpness = sum(f["sharpness"] * max(1e-5, f["area_ratio"]) for f in primary_faces) / total_area
        primary_count = len(primary_faces)
    else:
        overall_blink = "no_face"
        overall_smile = 0.0
        primary_count = 0
        raw_sharpness = _salient_grid_sharpness(gray_denoised)

    return {
        "dhash": dhash,
        "embedding": emb_bytes,
        "color_hist": color_hist_bytes,
        "faces": raw_faces,
        "face_count": len(raw_faces),
        "primary_face_count": primary_count,
        "blink_status": overall_blink,
        "smile_score": round(float(overall_smile), 3),
        "raw_sharpness": round(float(raw_sharpness), 3),
        "exposure_score": round(float(exposure_score), 2),
        "overexposed_pct": round(float(over_pct), 2),
        "underexposed_pct": round(float(under_pct), 2),
        "mean_luma": round(float(mean_luma), 2),
    }


def fallback_analysis_features() -> dict[str, Any]:
    """Neutral fallback features if a single file is unreadable/corrupted."""
    zero_emb = np.zeros(1024, dtype=np.float16).tobytes()
    zero_hist = np.zeros(48, dtype=np.float16).tobytes()
    return {
        "dhash": "0" * 16,
        "embedding": zero_emb,
        "color_hist": zero_hist,
        "faces": [],
        "face_count": 0,
        "primary_face_count": 0,
        "blink_status": "no_face",
        "smile_score": 0.0,
        "raw_sharpness": 0.0,
        "exposure_score": 50.0,
        "overexposed_pct": 0.0,
        "underexposed_pct": 0.0,
        "mean_luma": 128.0,
    }
