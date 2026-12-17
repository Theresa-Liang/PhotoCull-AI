"""100% offline AI post-processing engine: auto tone/WB, 8 color presets, and 478-landmark beauty."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

from app.config import FACE_LANDMARKER_MODEL

# Worker-local MediaPipe FaceLandmarker singleton
_RETOUCH_LANDMARKER: mp_vision.FaceLandmarker | None = None

DEFAULT_RECIPE: dict[str, Any] = {
    "preset": "none",
    "preset_strength": 80,
    "auto_tone": False,
    "auto_wb": False,
    "exposure": 0,
    "highlights": 0,
    "shadows": 0,
    "contrast": 0,
    "temperature": 0,
    "vibrance": 0,
    "sharpen": 0,
    "beauty_smooth": 0,
    "beauty_whiten": 0,
    "beauty_eye_bags": 0,
    "beauty_eye_bright": 0,
    "beauty_lips_teeth": 0,
    "beauty_slim": 0,
}

COLOR_PRESETS: list[dict[str, Any]] = [
    {
        "id": "none",
        "name": "原片无预设",
        "desc": "保持原始色彩科学，仅应用基础调节",
        "swatch": ["#3b4252", "#64748b"],
    },
    {
        "id": "natural",
        "name": "自然通透",
        "desc": "清亮通透日光感，肤色还原真实自然",
        "swatch": ["#e2c799", "#38bdf8"],
    },
    {
        "id": "wedding_clean",
        "name": "婚礼清透",
        "desc": "象牙通透肤色，高光柔和与香槟暖白",
        "swatch": ["#fde68a", "#f8fafc"],
    },
    {
        "id": "japanese_fresh",
        "name": "日系清新",
        "desc": "空气感明调，青蓝清淡阴影与柔和反差",
        "swatch": ["#bae6fd", "#a7f3d0"],
    },
    {
        "id": "fuji_cc",
        "name": "富士胶片 CC",
        "desc": "经典正片质感，深沉青灰暗部与克制红调",
        "swatch": ["#0f766e", "#f59e0b"],
    },
    {
        "id": "kodak_portra",
        "name": "柯达人像 400",
        "desc": "奶油金黄高光与温柔暖调人像肤色",
        "swatch": ["#fbbf24", "#d97706"],
    },
    {
        "id": "cinematic_warm",
        "name": "电影暖调",
        "desc": "橙青分色电影反差，氛围感人像与晚宴",
        "swatch": ["#ea580c", "#0e7490"],
    },
    {
        "id": "hongkong_retro",
        "name": "港风复古",
        "desc": "浓郁琥珀高光配墨绿胶片阴影",
        "swatch": ["#b45309", "#115e59"],
    },
    {
        "id": "bw_leica",
        "name": "徕卡黑白",
        "desc": "高微反差银盐单色，保留皮肤通透灰度",
        "swatch": ["#e5e7eb", "#18181b"],
    },
]

ONE_CLICK_MODES: dict[str, dict[str, Any]] = {
    "auto_p": {
        "name": "一键自动P图",
        "desc": "自动光影白平衡 + 婚礼清透调色 + 智能人像美颜（无人脸自动跳过美颜）",
        "recipe": {
            **DEFAULT_RECIPE,
            "preset": "wedding_clean",
            "preset_strength": 65,
            "auto_tone": True,
            "auto_wb": True,
            "sharpen": 25,
            "beauty_smooth": 45,
            "beauty_whiten": 24,
            "beauty_eye_bags": 40,
            "beauty_eye_bright": 35,
            "beauty_lips_teeth": 24,
            "beauty_slim": 14,
        },
    },
    "auto_adjust": {
        "name": "一键自动调节",
        "desc": "自动曝光纠正、高光回拉、暗部提亮与自然白平衡",
        "recipe": {
            **DEFAULT_RECIPE,
            "auto_tone": True,
            "auto_wb": True,
            "vibrance": 12,
            "sharpen": 20,
        },
    },
    "auto_beauty": {
        "name": "一键美颜",
        "desc": "保留毛孔质感的频闪磨皮 + 匀肤美白 + 去黑眼圈 + 提神亮眼 + 微瘦脸",
        "recipe": {
            **DEFAULT_RECIPE,
            "beauty_smooth": 55,
            "beauty_whiten": 30,
            "beauty_eye_bags": 45,
            "beauty_eye_bright": 40,
            "beauty_lips_teeth": 28,
            "beauty_slim": 18,
        },
    },
    "reset": {
        "name": "还原原片",
        "desc": "清除所有后期调节与美颜参数",
        "recipe": dict(DEFAULT_RECIPE),
    },
}

# MediaPipe 478-point landmark contour groups
_FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
)
_LEFT_EYE = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_RIGHT_EYE = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
_LEFT_BROW = (70, 63, 105, 66, 107, 55, 65, 52, 53, 46)
_RIGHT_BROW = (300, 293, 334, 296, 336, 285, 295, 282, 283, 276)
_OUTER_LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
_INNER_LIPS = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
_LEFT_JAW = (132, 58, 172, 136, 150, 149)
_RIGHT_JAW = (361, 288, 397, 365, 379, 378)


def _get_landmarker() -> mp_vision.FaceLandmarker:
    global _RETOUCH_LANDMARKER
    if _RETOUCH_LANDMARKER is None:
        if not FACE_LANDMARKER_MODEL.exists():
            raise FileNotFoundError(f"缺少人脸模型文件: {FACE_LANDMARKER_MODEL}")
        face_bytes = Path(FACE_LANDMARKER_MODEL).read_bytes()
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=face_bytes),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=12,
            min_face_detection_confidence=0.30,
            min_face_presence_confidence=0.30,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        _RETOUCH_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(opts)
    return _RETOUCH_LANDMARKER


def detect_face_landmarks(rgb_arr: np.ndarray) -> list[np.ndarray]:
    """Detect up to 12 faces and return list of (478, 2) normalized float32 landmark arrays."""
    h, w = rgb_arr.shape[:2]
    if max(h, w) > 1024:
        scale = 1024.0 / max(h, w)
        small = cv2.resize(
            rgb_arr,
            (max(32, int(w * scale)), max(32, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = np.ascontiguousarray(rgb_arr)

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
    res = _get_landmarker().detect(mp_img)
    faces: list[np.ndarray] = []
    if res.face_landmarks:
        for lm_list in res.face_landmarks:
            pts = np.array([(lm.x, lm.y) for lm in lm_list], dtype=np.float32)
            faces.append(pts)
    return faces


def normalize_recipe(recipe: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_RECIPE)
    if recipe:
        for k, default_v in DEFAULT_RECIPE.items():
            if k in recipe:
                v = recipe[k]
                if isinstance(default_v, bool):
                    out[k] = bool(v)
                elif isinstance(default_v, str):
                    out[k] = str(v)
                else:
                    try:
                        out[k] = float(v)
                    except (TypeError, ValueError):
                        pass
    return out


# -------------------- Face ROI Beauty Operations --------------------


def _poly_pts(lm_roi: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    return np.round(lm_roi[list(indices)]).astype(np.int32)


def _feather_mask(mask: np.ndarray, ksize: int) -> np.ndarray:
    k = max(3, ksize | 1)
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (k, k), 0)
    return np.clip(blurred, 0.0, 1.0)


def _apply_jaw_slim(
    roi_u8: np.ndarray, lm_roi: np.ndarray, strength_01: float
) -> tuple[np.ndarray, np.ndarray]:
    """Subtle inward jawline slimming toward face centerline via smooth Gaussian remap."""
    h, w = roi_u8.shape[:2]
    if strength_01 <= 0.01 or h < 24 or w < 24:
        return roi_u8, lm_roi

    center_pt = (lm_roi[6] + lm_roi[152]) * 0.5
    face_w = max(20.0, float(np.max(lm_roi[:, 0]) - np.min(lm_roi[:, 0])))
    radius = face_w * 0.30
    max_shift = face_w * 0.038 * strength_01

    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    dx_map = np.zeros((h, w), dtype=np.float32)
    dy_map = np.zeros((h, w), dtype=np.float32)

    for jaw_idx in (_LEFT_JAW + _RIGHT_JAW):
        jx, jy = float(lm_roi[jaw_idx, 0]), float(lm_roi[jaw_idx, 1])
        vec_x = float(center_pt[0]) - jx
        vec_y = (float(center_pt[1]) - jy) * 0.35
        norm = math.hypot(vec_x, vec_y)
        if norm < 1e-3:
            continue
        ux, uy = vec_x / norm, vec_y / norm

        dist2 = (grid_x - jx) ** 2 + (grid_y - jy) ** 2
        falloff = np.exp(-dist2 / (2.0 * (radius * 0.45) ** 2))
        # Inverse remap samples slightly outward so rendered pixels pull inward
        dx_map -= ux * max_shift * falloff
        dy_map -= uy * max_shift * falloff

    map_x = np.clip(grid_x + dx_map, 0, w - 1)
    map_y = np.clip(grid_y + dy_map, 0, h - 1)
    warped = cv2.remap(roi_u8, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Shift jawline landmark coords proportionally so subsequent masks stay aligned
    new_lm = lm_roi.copy()
    for jaw_idx in (_LEFT_JAW + _RIGHT_JAW):
        jx, jy = float(new_lm[jaw_idx, 0]), float(new_lm[jaw_idx, 1])
        vec_x = float(center_pt[0]) - jx
        vec_y = (float(center_pt[1]) - jy) * 0.35
        norm = math.hypot(vec_x, vec_y)
        if norm > 1e-3:
            new_lm[jaw_idx, 0] += (vec_x / norm) * max_shift * 0.8
            new_lm[jaw_idx, 1] += (vec_y / norm) * max_shift * 0.8

    return warped, new_lm


def _retouch_single_face(
    full_rgb: np.ndarray,
    landmarks_norm: np.ndarray,
    recipe: dict[str, Any],
) -> np.ndarray:
    """Apply localized beauty adjustments inside a single padded face ROI."""
    img_h, img_w = full_rgb.shape[:2]
    xs = landmarks_norm[:, 0] * img_w
    ys = landmarks_norm[:, 1] * img_h
    fx1, fx2 = float(np.min(xs)), float(np.max(xs))
    fy1, fy2 = float(np.min(ys)), float(np.max(ys))
    fw = max(12.0, fx2 - fx1)
    fh = max(12.0, fy2 - fy1)

    pad_x = fw * 0.25
    pad_y = fh * 0.25
    rx1 = max(0, int(math.floor(fx1 - pad_x)))
    ry1 = max(0, int(math.floor(fy1 - pad_y)))
    rx2 = min(img_w, int(math.ceil(fx2 + pad_x)))
    ry2 = min(img_h, int(math.ceil(fy2 + pad_y)))

    if rx2 - rx1 < 20 or ry2 - ry1 < 20:
        return full_rgb

    roi = full_rgb[ry1:ry2, rx1:rx2].copy()
    rh, rw = roi.shape[:2]
    lm_roi = np.column_stack([xs - rx1, ys - ry1]).astype(np.float32)

    smooth_s = max(0.0, min(1.0, recipe["beauty_smooth"] / 100.0))
    whiten_s = max(0.0, min(1.0, recipe["beauty_whiten"] / 100.0))
    bags_s = max(0.0, min(1.0, recipe["beauty_eye_bags"] / 100.0))
    eye_s = max(0.0, min(1.0, recipe["beauty_eye_bright"] / 100.0))
    lips_s = max(0.0, min(1.0, recipe["beauty_lips_teeth"] / 100.0))
    slim_s = max(0.0, min(1.0, recipe["beauty_slim"] / 100.0))

    # 1. Optional gentle jawline slimming
    if slim_s > 0.01:
        roi, lm_roi = _apply_jaw_slim(roi, lm_roi, slim_s)

    # Downscale working copy slightly if face ROI is huge (> 900px) so bilateral filter stays fast
    work_scale = 1.0
    if max(rh, rw) > 900:
        work_scale = 900.0 / max(rh, rw)

    # Build anatomical masks at ROI resolution
    oval_mask = np.zeros((rh, rw), dtype=np.float32)
    cv2.fillPoly(oval_mask, [_poly_pts(lm_roi, _FACE_OVAL)], 1.0)

    exclude_mask = np.zeros((rh, rw), dtype=np.float32)
    for idx_tuple in (_LEFT_EYE, _RIGHT_EYE, _LEFT_BROW, _RIGHT_BROW, _OUTER_LIPS):
        cv2.fillPoly(exclude_mask, [_poly_pts(lm_roi, idx_tuple)], 1.0)
    dil_k = max(3, int(fw * 0.028) | 1)
    exclude_mask = cv2.dilate(exclude_mask, np.ones((dil_k, dil_k), np.uint8))

    # Combine with soft YCrCb skin-color gate to protect hair/glasses/frames
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[:, :, 1].astype(np.float32)
    cb = ycrcb[:, :, 2].astype(np.float32)
    color_gate = ((cr >= 126.0) & (cr <= 185.0) & (cb >= 72.0) & (cb <= 136.0)).astype(np.float32)
    color_gate = _feather_mask(color_gate, max(5, int(fw * 0.04)))

    skin_raw = np.clip(oval_mask * (1.0 - exclude_mask) * (0.35 + 0.65 * color_gate), 0.0, 1.0)
    skin_mask = _feather_mask(skin_raw, max(7, int(fw * 0.06)))[:, :, None]

    roi_f = roi.astype(np.float32)

    # 2. Frequency-separation skin smoothing (keeps natural pore micro-texture!)
    if smooth_s > 0.01:
        if work_scale < 1.0:
            small_roi = cv2.resize(
                roi,
                (max(16, int(rw * work_scale)), max(16, int(rh * work_scale))),
                interpolation=cv2.INTER_AREA,
            )
            d_val = max(5, int(11 * smooth_s) | 1)
            bilat_small = cv2.bilateralFilter(small_roi, d=d_val, sigmaColor=22 + 32 * smooth_s, sigmaSpace=14 + 18 * smooth_s)
            low_freq = cv2.resize(bilat_small, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        else:
            d_val = max(5, int(7 + 8 * smooth_s) | 1)
            low_freq = cv2.bilateralFilter(roi, d=d_val, sigmaColor=20 + 30 * smooth_s, sigmaSpace=12 + 16 * smooth_s).astype(np.float32)

        high_freq = roi_f - low_freq
        keep_texture = 1.0 - 0.68 * smooth_s  # Retain 32%+ natural texture at 100% slider
        smoothed = np.clip(low_freq + high_freq * keep_texture, 0.0, 255.0)
        roi_f = roi_f * (1.0 - skin_mask * (0.82 * smooth_s)) + smoothed * (skin_mask * (0.82 * smooth_s))

    # 3. Skin brightening & tone evening (Lab L* lift + gentle redness neutralization)
    if whiten_s > 0.01:
        lab = cv2.cvtColor(np.clip(roi_f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        # Mild L* lift attenuated near already-bright highlights so skin never clips
        l_chan = lab[:, :, 0]
        headroom = np.clip((242.0 - l_chan) / 140.0, 0.15, 1.0)
        lab[:, :, 0] = np.clip(l_chan + 14.0 * whiten_s * headroom, 0.0, 255.0)
        lab[:, :, 1] = np.clip(lab[:, :, 1] - 1.8 * whiten_s, 0.0, 255.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] - 2.4 * whiten_s, 0.0, 255.0)
        whitened = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        roi_f = roi_f * (1.0 - skin_mask) + whitened * skin_mask

    # 4. Under-eye dark circle softening
    if bags_s > 0.01:
        bags_mask = np.zeros((rh, rw), dtype=np.float32)
        for eye_idx in (_LEFT_EYE, _RIGHT_EYE):
            e_pts = lm_roi[list(eye_idx)]
            ex1, ex2 = float(np.min(e_pts[:, 0])), float(np.max(e_pts[:, 0]))
            ey1, ey2 = float(np.min(e_pts[:, 1])), float(np.max(e_pts[:, 1]))
            ew = max(4.0, ex2 - ex1)
            eh = max(2.0, ey2 - ey1)
            cx = int(round((ex1 + ex2) * 0.5))
            cy = int(round(ey2 + max(eh * 0.85, ew * 0.18)))
            ax = max(3, int(round(ew * 0.45)))
            ay = max(2, int(round(max(eh * 0.55, ew * 0.16))))
            cv2.ellipse(bags_mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)

        # Exclude actual eye interior so eyelashes/iris aren't washed out
        eye_excl = np.zeros((rh, rw), dtype=np.float32)
        cv2.fillPoly(eye_excl, [_poly_pts(lm_roi, _LEFT_EYE)], 1.0)
        cv2.fillPoly(eye_excl, [_poly_pts(lm_roi, _RIGHT_EYE)], 1.0)
        bags_mask = np.clip(bags_mask * (1.0 - eye_excl), 0.0, 1.0)
        bags_m = _feather_mask(bags_mask, max(5, int(fw * 0.04)))[:, :, None]

        blur_k = max(5, int(fw * 0.07) | 1)
        soft_under = cv2.GaussianBlur(roi_f, (blur_k, blur_k), 0)
        lifted_under = np.clip(soft_under * (1.0 + 0.10 * bags_s) + 6.0 * bags_s, 0.0, 255.0)
        alpha = bags_m * (0.62 * bags_s)
        roi_f = roi_f * (1.0 - alpha) + lifted_under * alpha

    # 5. Eye brightening & micro-contrast
    if eye_s > 0.01:
        eye_mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.fillPoly(eye_mask, [_poly_pts(lm_roi, _LEFT_EYE)], 1.0)
        cv2.fillPoly(eye_mask, [_poly_pts(lm_roi, _RIGHT_EYE)], 1.0)
        eye_m = _feather_mask(eye_mask, max(3, int(fw * 0.018)))[:, :, None]

        eye_blur = cv2.GaussianBlur(roi_f, (0, 0), sigmaX=1.4)
        eye_sharp = np.clip(roi_f + (roi_f - eye_blur) * (0.75 * eye_s) + 6.0 * eye_s, 0.0, 255.0)
        roi_f = roi_f * (1.0 - eye_m) + eye_sharp * eye_m

    # 6. Rosy lips + teeth whitening
    if lips_s > 0.01:
        outer_lip = np.zeros((rh, rw), dtype=np.float32)
        inner_lip = np.zeros((rh, rw), dtype=np.float32)
        cv2.fillPoly(outer_lip, [_poly_pts(lm_roi, _OUTER_LIPS)], 1.0)
        cv2.fillPoly(inner_lip, [_poly_pts(lm_roi, _INNER_LIPS)], 1.0)
        lip_ring = np.clip(outer_lip - inner_lip, 0.0, 1.0)
        lip_m = _feather_mask(lip_ring, max(3, int(fw * 0.016)))[:, :, None]
        teeth_m = _feather_mask(inner_lip, max(3, int(fw * 0.012)))[:, :, None]

        lab_l = cv2.cvtColor(np.clip(roi_f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        # Lip rosy tint (slight +a* red-pink) & slight richness
        rosy = lab_l.copy()
        rosy[:, :, 1] = np.clip(rosy[:, :, 1] + 9.0 * lips_s, 0.0, 255.0)
        rosy[:, :, 0] = np.clip(rosy[:, :, 0] - 2.5 * lips_s, 0.0, 255.0)
        rosy_rgb = cv2.cvtColor(rosy.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        roi_f = roi_f * (1.0 - lip_m * 0.75) + rosy_rgb * (lip_m * 0.75)

        # Teeth whitening only on bright pixels inside mouth opening
        if np.max(teeth_m) > 0.05:
            lab_t = cv2.cvtColor(np.clip(roi_f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            bright_gate = np.clip((lab_t[:, :, 0] - 115.0) / 50.0, 0.0, 1.0)[:, :, None]
            lab_t[:, :, 2] = np.clip(lab_t[:, :, 2] - 12.0 * lips_s, 0.0, 255.0)
            lab_t[:, :, 0] = np.clip(lab_t[:, :, 0] + 10.0 * lips_s, 0.0, 255.0)
            teeth_rgb = cv2.cvtColor(lab_t.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
            t_alpha = teeth_m * bright_gate * 0.85
            roi_f = roi_f * (1.0 - t_alpha) + teeth_rgb * t_alpha

    # Softly blend the edited ROI back into full_rgb (especially important if jaw slimming ran)
    edge_blend = np.ones((rh, rw), dtype=np.float32)
    b_margin = max(4, int(min(rh, rw) * 0.06))
    edge_blend[:b_margin, :] = np.linspace(0.0, 1.0, b_margin)[:, None]
    edge_blend[-b_margin:, :] = np.linspace(1.0, 0.0, b_margin)[:, None]
    edge_blend[:, :b_margin] *= np.linspace(0.0, 1.0, b_margin)[None, :]
    edge_blend[:, -b_margin:] *= np.linspace(1.0, 0.0, b_margin)[None, :]
    eb3 = edge_blend[:, :, None]

    out = full_rgb.copy()
    out[ry1:ry2, rx1:rx2] = np.clip(
        full_rgb[ry1:ry2, rx1:rx2].astype(np.float32) * (1.0 - eb3) + roi_f * eb3,
        0.0,
        255.0,
    ).astype(np.uint8)
    return out


# -------------------- Vectorized Tone & Color Grading --------------------


def _apply_auto_wb(arr_f: np.ndarray) -> np.ndarray:
    """Gentle clamped gray-world white balance preserving warm skin/scene ambiance."""
    # Sample midtones (avoid deep black / clipped white)
    luma = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
    mask = (luma > 0.10) & (luma < 0.90)
    if np.sum(mask) < 64:
        means = np.mean(arr_f, axis=(0, 1))
    else:
        means = np.mean(arr_f[mask], axis=0)
    avg = float(np.mean(means))
    gains = np.where(means > 1e-4, avg / means, 1.0)
    # Blend 55% toward neutral and clamp strictly so color cast correction never over-cools
    gains = 1.0 + (gains - 1.0) * 0.55
    gains = np.clip(gains, 0.88, 1.14).astype(np.float32)
    return np.clip(arr_f * gains[None, None, :], 0.0, 1.0)


def _compute_auto_tone_deltas(arr_f: np.ndarray) -> dict[str, float]:
    """Analyze image luminance distribution to suggest natural exposure/highlight/shadow/contrast."""
    luma = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
    p02, p50, p98 = np.percentile(luma, [2, 50, 98])
    high_clip = float(np.mean(luma > 0.93))
    low_clip = float(np.mean(luma < 0.10))

    # Target median around 0.46 (pleasant commercial brightness)
    exp_delta = float(np.clip((0.46 - p50) * 65.0, -18.0, 24.0))
    hl_delta = -min(45.0, high_clip * 320.0) if high_clip > 0.03 else 0.0
    sh_delta = min(48.0, low_clip * 180.0 + max(0.0, (0.14 - p02) * 140.0)) if (low_clip > 0.12 or p02 < 0.04) else 10.0
    dyn_range = float(p98 - p02)
    contrast_delta = float(np.clip((0.78 - dyn_range) * 45.0, -8.0, 18.0))
    return {
        "exposure": exp_delta,
        "highlights": hl_delta,
        "shadows": sh_delta,
        "contrast": contrast_delta,
    }


def _apply_vibrance(arr_f: np.ndarray, vib_val: float) -> np.ndarray:
    """Skin-protected vibrance: boosts muted cool/mid colors while protecting orange-red skin."""
    if abs(vib_val) < 0.5:
        return arr_f
    amt = vib_val / 50.0  # -1..+1
    max_c = np.max(arr_f, axis=2)
    min_c = np.min(arr_f, axis=2)
    sat = max_c - min_c
    luma = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]

    # Protect warm orange-red skin pixels (R > G > B) from over-saturation when boosting
    skin_protect = np.clip((arr_f[:, :, 0] - arr_f[:, :, 1]) * 3.0, 0.0, 0.65)
    weight = (1.0 - sat) * (1.0 - (skin_protect if amt > 0 else 0.0))
    scale = 1.0 + amt * 0.55 * weight
    out = luma[:, :, None] + (arr_f - luma[:, :, None]) * scale[:, :, None]
    return np.clip(out, 0.0, 1.0)


def _apply_color_preset(arr_f: np.ndarray, preset: str, strength_pct: float) -> np.ndarray:
    """Apply vectorized commercial color grading preset blended by strength_pct [0..100]."""
    s = max(0.0, min(1.0, strength_pct / 100.0))
    if preset == "none" or s <= 0.01:
        return arr_f

    graded = arr_f.copy()
    luma = 0.299 * graded[:, :, 0] + 0.587 * graded[:, :, 1] + 0.114 * graded[:, :, 2]
    shadow_w = np.clip((0.5 - luma) * 2.0, 0.0, 1.0)[:, :, None]
    high_w = np.clip((luma - 0.5) * 2.0, 0.0, 1.0)[:, :, None]

    if preset == "natural":
        graded = np.clip(0.5 + (graded - 0.5) * 1.07, 0.0, 1.0)
        graded += shadow_w * np.array([0.0, 0.008, 0.015], dtype=np.float32)
        graded = _apply_vibrance(graded, 10.0)
    elif preset == "wedding_clean":
        # Airy lifted blacks, soft highlights, clean champagne-ivory skin glow
        graded = np.clip(graded * 1.04 + 0.015, 0.0, 1.0)
        graded = np.clip(0.5 + (graded - 0.5) * 1.04, 0.0, 1.0)
        graded += high_w * np.array([0.020, 0.012, -0.008], dtype=np.float32)
        graded += shadow_w * np.array([0.018, 0.016, 0.022], dtype=np.float32)
        graded = _apply_vibrance(graded, 8.0)
    elif preset == "japanese_fresh":
        # Bright airy highlights, soft matte shadows, cool cyan-teal tint
        graded = np.clip(graded * 0.94 + 0.048, 0.0, 1.0)
        graded += shadow_w * np.array([-0.012, 0.018, 0.036], dtype=np.float32)
        graded += high_w * np.array([0.012, 0.014, 0.020], dtype=np.float32)
        graded = _apply_vibrance(graded, -10.0)
    elif preset == "fuji_cc":
        # Classic Chrome: deep punchy shadows, teal-blue shadow cast, slightly muted reds
        graded = np.clip(0.5 + (graded - 0.5) * 1.14, 0.0, 1.0)
        graded += shadow_w * np.array([-0.018, 0.012, 0.028], dtype=np.float32)
        graded += high_w * np.array([0.014, 0.006, -0.014], dtype=np.float32)
        graded = _apply_vibrance(graded, -8.0)
    elif preset == "kodak_portra":
        # Warm golden midtones/highlights, creamy matte blacks
        graded = np.clip(graded * 0.96 + 0.025, 0.0, 1.0)
        graded += high_w * np.array([0.028, 0.016, -0.018], dtype=np.float32)
        graded += shadow_w * np.array([0.022, 0.012, 0.004], dtype=np.float32)
        graded = _apply_vibrance(graded, 10.0)
    elif preset == "cinematic_warm":
        # Orange highlights + cool teal shadows + filmic contrast
        graded = np.clip(0.5 + (graded - 0.5) * 1.18, 0.0, 1.0)
        graded += high_w * np.array([0.042, 0.014, -0.035], dtype=np.float32)
        graded += shadow_w * np.array([-0.028, 0.014, 0.038], dtype=np.float32)
    elif preset == "hongkong_retro":
        # Nostalgic amber highlights + emerald/teal deep shadows
        graded = np.clip(0.5 + (graded - 0.5) * 1.15, 0.0, 1.0)
        graded += high_w * np.array([0.045, 0.022, -0.032], dtype=np.float32)
        graded += shadow_w * np.array([-0.022, 0.026, 0.018], dtype=np.float32)
    elif preset == "bw_leica":
        # Flattering red-weighted luminance with crisp S-curve contrast
        mono = 0.36 * graded[:, :, 0] + 0.52 * graded[:, :, 1] + 0.12 * graded[:, :, 2]
        mono = np.clip(0.5 + (mono - 0.5) * 1.24, 0.0, 1.0)
        graded = np.stack([mono, mono, mono], axis=2)

    graded = np.clip(graded, 0.0, 1.0)
    return np.clip(arr_f * (1.0 - s) + graded * s, 0.0, 1.0)


def apply_retouch(
    pil_img: Image.Image,
    recipe: dict[str, Any] | None = None,
    cached_landmarks: list[np.ndarray] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """
    Apply full AI post-processing pipeline to an RGB PIL image without modifying the original.
    Returns (retouched_pil_image, stats_dict).
    """
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    cfg = normalize_recipe(recipe)
    rgb = np.asarray(pil_img, dtype=np.uint8)

    has_beauty = any(
        cfg[k] > 0.5
        for k in (
            "beauty_smooth",
            "beauty_whiten",
            "beauty_eye_bags",
            "beauty_eye_bright",
            "beauty_lips_teeth",
            "beauty_slim",
        )
    )

    faces_retouched = 0
    if has_beauty:
        landmarks = (
            cached_landmarks
            if cached_landmarks is not None
            else detect_face_landmarks(rgb)
        )
        for lm in landmarks:
            rgb = _retouch_single_face(rgb, lm, cfg)
            faces_retouched += 1

    arr_f = rgb.astype(np.float32) / 255.0

    # Auto White Balance
    if cfg["auto_wb"]:
        arr_f = _apply_auto_wb(arr_f)

    # Auto Tone + manual tone offsets
    auto_deltas = {"exposure": 0.0, "highlights": 0.0, "shadows": 0.0, "contrast": 0.0}
    if cfg["auto_tone"]:
        auto_deltas = _compute_auto_tone_deltas(arr_f)

    eff_exp = float(np.clip(cfg["exposure"] + auto_deltas["exposure"], -60.0, 60.0))
    eff_hl = float(np.clip(cfg["highlights"] + auto_deltas["highlights"], -100.0, 100.0))
    eff_sh = float(np.clip(cfg["shadows"] + auto_deltas["shadows"], -100.0, 100.0))
    eff_con = float(np.clip(cfg["contrast"] + auto_deltas["contrast"], -60.0, 60.0))

    # Exposure (EV-like power / gain curve with soft highlight rolloff)
    if abs(eff_exp) > 0.5:
        ev = eff_exp / 32.0
        gain = math.pow(2.0, ev)
        arr_f = np.clip(arr_f * gain, 0.0, 1.0)

    # Highlights & Shadows via smooth luminance mask
    if abs(eff_hl) > 0.5 or abs(eff_sh) > 0.5:
        luma = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
        if abs(eff_hl) > 0.5:
            hl_mask = np.clip((luma - 0.52) / 0.48, 0.0, 1.0)[:, :, None]
            arr_f = np.clip(arr_f + (eff_hl / 100.0) * 0.26 * hl_mask, 0.0, 1.0)
        if abs(eff_sh) > 0.5:
            sh_mask = np.clip((0.48 - luma) / 0.48, 0.0, 1.0)[:, :, None]
            arr_f = np.clip(arr_f + (eff_sh / 100.0) * 0.28 * sh_mask, 0.0, 1.0)

    # Contrast
    if abs(eff_con) > 0.5:
        factor = 1.0 + (eff_con / 100.0) * 0.9
        arr_f = np.clip(0.5 + (arr_f - 0.5) * factor, 0.0, 1.0)

    # Temperature (-50 cool blue .. +50 warm amber)
    if abs(cfg["temperature"]) > 0.5:
        t = cfg["temperature"] / 50.0
        r_gain = 1.0 + 0.10 * t
        g_gain = 1.0 + 0.02 * t
        b_gain = 1.0 - 0.11 * t
        gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)
        arr_f = np.clip(arr_f * gains[None, None, :], 0.0, 1.0)

    # Vibrance
    arr_f = _apply_vibrance(arr_f, cfg["vibrance"])

    # Color Preset
    arr_f = _apply_color_preset(arr_f, cfg["preset"], cfg["preset_strength"])

    out_u8 = np.clip(arr_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    # Sharpening (Unsharp Mask)
    if cfg["sharpen"] > 0.5:
        amount = (cfg["sharpen"] / 100.0) * 0.85
        blurred = cv2.GaussianBlur(out_u8, (0, 0), sigmaX=1.2)
        out_u8 = cv2.addWeighted(out_u8, 1.0 + amount, blurred, -amount, 0)

    return Image.fromarray(out_u8), {
        "faces_retouched": faces_retouched,
        "auto_deltas": auto_deltas,
    }
