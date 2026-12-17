"""Hybrid burst/visual clustering, relative quality scoring, and Top-K selection."""

from __future__ import annotations

import json
from typing import Any

import numpy as np


def _decode_vec(blob: bytes | None, dim: int) -> np.ndarray:
    if not blob:
        return np.zeros(dim, dtype=np.float32)
    arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
    if arr.size != dim:
        out = np.zeros(dim, dtype=np.float32)
        n = min(dim, arr.size)
        out[:n] = arr[:n]
        return out
    return arr


def _decode_dhash(dhash_hex: str) -> int:
    if not dhash_hex:
        return 0
    try:
        return int(dhash_hex, 16)
    except ValueError:
        return 0


def _pair_similarity(
    emb_a: np.ndarray,
    dhash_a: int,
    hist_a: np.ndarray,
    emb_b: np.ndarray,
    dhash_b: int,
    hist_b: np.ndarray,
) -> float:
    emb_sim = float(np.dot(emb_a, emb_b))
    hamming = (dhash_a ^ dhash_b).bit_count()
    dhash_sim = 1.0 - (hamming / 64.0)
    hist_sim = float(np.dot(hist_a, hist_b))
    return 0.65 * emb_sim + 0.20 * dhash_sim + 0.15 * hist_sim


DEFAULT_WEIGHTS: dict[str, float] = {
    "focus": 42.0,
    "eye": 32.0,
    "smile": 14.0,
    "exposure": 12.0,
}


def _normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        for k in DEFAULT_WEIGHTS:
            if k in weights:
                try:
                    w[k] = max(0.0, float(weights[k]))
                except (TypeError, ValueError):
                    pass
    if sum(w.values()) <= 0:
        return dict(DEFAULT_WEIGHTS)
    return w


def _cluster_hybrid(
    items: list[dict[str, Any]],
    similarity_threshold: float,
    time_window_sec: float,
    max_group_size: int = 20,
) -> list[list[int]]:
    """Chronological window + visual similarity burst clustering with optional size cap."""
    finished: list[list[int]] = []
    # Each active cluster tracks member indices, centroid emb/hist, last idx, first_ts, last_ts
    active: list[dict[str, Any]] = []
    max_span = max(time_window_sec * 3.0, 180.0) if max_group_size > 0 else 1e12

    for idx, it in enumerate(items):
        ts = it["capture_ts"]
        emb = it["emb"]
        dhash = it["dhash_int"]
        hist = it["hist"]

        still_active: list[dict[str, Any]] = []
        best_cluster: dict[str, Any] | None = None
        best_sim = -1.0

        for cl in active:
            dt = ts - cl["last_ts"]
            span = ts - cl["first_ts"]
            at_cap = max_group_size > 0 and len(cl["indices"]) >= max_group_size
            if dt > time_window_sec or at_cap or span > max_span:
                finished.append(cl["indices"])
                continue
            still_active.append(cl)

            eff_thresh = (
                max(0.55, similarity_threshold - 0.06)
                if dt <= 3.0
                else similarity_threshold
            )
            last_it = items[cl["last_idx"]]
            sim_last = _pair_similarity(
                emb, dhash, hist, last_it["emb"], last_it["dhash_int"], last_it["hist"]
            )
            sim_cent = _pair_similarity(
                emb, dhash, hist, cl["cent_emb"], last_it["dhash_int"], cl["cent_hist"]
            )
            sim = max(sim_last, sim_cent)
            if sim >= eff_thresh and sim > best_sim:
                best_sim = sim
                best_cluster = cl

        active = still_active
        if best_cluster is not None:
            n = len(best_cluster["indices"])
            new_emb = best_cluster["cent_emb"] * n + emb
            norm_e = float(np.linalg.norm(new_emb))
            if norm_e > 1e-8:
                new_emb = new_emb / norm_e
            new_hist = best_cluster["cent_hist"] * n + hist
            norm_h = float(np.linalg.norm(new_hist))
            if norm_h > 1e-8:
                new_hist = new_hist / norm_h

            best_cluster["indices"].append(idx)
            best_cluster["cent_emb"] = new_emb
            best_cluster["cent_hist"] = new_hist
            best_cluster["last_idx"] = idx
            best_cluster["last_ts"] = ts
        else:
            active.append(
                {
                    "indices": [idx],
                    "cent_emb": emb.copy(),
                    "cent_hist": hist.copy(),
                    "last_idx": idx,
                    "first_ts": ts,
                    "last_ts": ts,
                }
            )

    for cl in active:
        finished.append(cl["indices"])
    return finished


def _cluster_visual_only(
    items: list[dict[str, Any]],
    similarity_threshold: float,
    max_group_size: int = 20,
) -> list[list[int]]:
    """Time-agnostic visual scene deduplication accelerated by NumPy centroid matrix."""
    clusters: list[dict[str, Any]] = []
    centroid_embs: list[np.ndarray] = []

    for idx, it in enumerate(items):
        emb = it["emb"]
        dhash = it["dhash_int"]
        hist = it["hist"]

        best_ci = -1
        best_sim = -1.0

        if centroid_embs:
            mat = np.vstack(centroid_embs)
            emb_sims = mat @ emb
            # Pre-filter candidates whose embedding cosine could possibly meet threshold
            min_emb = max(0.0, (similarity_threshold - 0.35) / 0.65)
            cand_indices = np.where(emb_sims >= min_emb)[0]
            # Check top 12 candidates in detail
            if cand_indices.size > 12:
                top_order = np.argsort(emb_sims[cand_indices])[::-1][:12]
                cand_indices = cand_indices[top_order]

            for ci in cand_indices:
                cl = clusters[int(ci)]
                if max_group_size > 0 and len(cl["indices"]) >= max_group_size:
                    continue
                rep = items[cl["last_idx"]]
                sim_cent = _pair_similarity(
                    emb, dhash, hist, cl["cent_emb"], rep["dhash_int"], cl["cent_hist"]
                )
                sim_last = _pair_similarity(
                    emb, dhash, hist, rep["emb"], rep["dhash_int"], rep["hist"]
                )
                sim = max(sim_cent, sim_last)
                if sim >= similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_ci = int(ci)

        if best_ci >= 0:
            cl = clusters[best_ci]
            n = len(cl["indices"])
            new_emb = cl["cent_emb"] * n + emb
            norm_e = float(np.linalg.norm(new_emb))
            if norm_e > 1e-8:
                new_emb = new_emb / norm_e
            new_hist = cl["cent_hist"] * n + hist
            norm_h = float(np.linalg.norm(new_hist))
            if norm_h > 1e-8:
                new_hist = new_hist / norm_h

            cl["indices"].append(idx)
            cl["cent_emb"] = new_emb
            cl["cent_hist"] = new_hist
            cl["last_idx"] = idx
            centroid_embs[best_ci] = new_emb
        else:
            clusters.append(
                {
                    "indices": [idx],
                    "cent_emb": emb.copy(),
                    "cent_hist": hist.copy(),
                    "last_idx": idx,
                }
            )
            centroid_embs.append(emb.copy())

    return [c["indices"] for c in clusters]


def score_and_select_group(
    group_items: list[dict[str, Any]],
    keep_per_group: int = 2,
    respect_locks: bool = True,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """
    Score all photos within a single cluster relative to each other, assign diagnostic tags,
    and select Top-K via quality-first MMR diversity.
    Supports customizable AI dimension weights and per-photo manual_weight adjustments.
    """
    n = len(group_items)
    if n == 0:
        return []

    w_cfg = _normalize_weights(weights)
    max_raw_sharp = max((float(it["raw_sharpness"]) for it in group_items), default=0.0)
    is_singleton = n == 1

    scored: list[dict[str, Any]] = []
    for it in group_items:
        raw_sharp = float(it["raw_sharpness"])
        rel_focus = (raw_sharp / max_raw_sharp * 100.0) if max_raw_sharp > 1e-3 else 50.0
        abs_focus = min(100.0, (raw_sharp / 28.0) * 100.0)
        focus_score = 0.65 * rel_focus + 0.35 * abs_focus

        is_blurry = (raw_sharp < 7.5) or (
            n > 1 and max_raw_sharp > 12.0 and raw_sharp < 0.52 * max_raw_sharp
        )

        blink = it["blink_status"]
        primary_faces = int(it["primary_face_count"])
        smile = float(it["smile_score"])
        exp_score = float(it["exposure_score"])
        over_pct = float(it["overexposed_pct"])
        under_pct = float(it["underexposed_pct"])
        mean_luma = float(it["mean_luma"])
        mw = float(it.get("manual_weight", 0.0) or 0.0)

        if primary_faces > 0:
            eye_open_score = 98.0 if blink == "open" else (55.0 if blink == "half" else 12.0)
            expression_score = min(100.0, 58.0 + smile * 42.0)
            w_sum = w_cfg["focus"] + w_cfg["eye"] + w_cfg["smile"] + w_cfg["exposure"]
            ai_score = (
                w_cfg["focus"] * focus_score
                + w_cfg["eye"] * eye_open_score
                + w_cfg["smile"] * expression_score
                + w_cfg["exposure"] * exp_score
            ) / (w_sum if w_sum > 0 else 100.0)
            if blink == "closed":
                ai_score -= 28.0
            elif blink == "half":
                ai_score -= 10.0
            if is_blurry:
                ai_score -= 22.0
        else:
            nf_sum = w_cfg["focus"] + w_cfg["exposure"]
            if nf_sum <= 0:
                ai_score = 0.75 * focus_score + 0.25 * exp_score
            else:
                ai_score = (w_cfg["focus"] * focus_score + w_cfg["exposure"] * exp_score) / nf_sum
            if is_blurry:
                ai_score -= 22.0

        ai_score = max(0.0, min(100.0, ai_score + mw))

        tags: list[str] = []
        if mw > 0.5:
            tags.append(f"人工 +{int(round(mw))}")
        elif mw < -0.5:
            tags.append(f"人工 {int(round(mw))}")
        if is_singleton:
            tags.append("单张独立")
        if primary_faces > 0:
            if blink == "open":
                tags.append("睁眼")
            elif blink == "half":
                tags.append("半睁")
            elif blink == "closed":
                tags.append("闭眼")
            if smile >= 0.35:
                tags.append("微笑")
        if is_blurry:
            tags.append("糊片")
        if over_pct >= 6.0 or mean_luma >= 220.0:
            tags.append("过曝")
        elif under_pct >= 18.0 or mean_luma <= 38.0:
            tags.append("欠曝")

        scored.append(
            {
                **it,
                "manual_weight": mw,
                "group_sharpness": round(focus_score, 2),
                "ai_score": round(ai_score, 2),
                "is_blurry": is_blurry,
                "tags": tags,
            }
        )

    # Mark sharpest photo in multi-photo group if not blurry
    if n > 1:
        best_sharp_idx = max(range(n), key=lambda i: float(scored[i]["raw_sharpness"]))
        if not scored[best_sharp_idx]["is_blurry"]:
            insert_pos = 1 if scored[best_sharp_idx]["manual_weight"] != 0 else 0
            scored[best_sharp_idx]["tags"].insert(insert_pos, "焦点最佳")

    # Select Top-K using quality-first MMR, prioritizing manually boosted shots
    if is_singleton:
        singleton_reject = (
            scored[0]["manual_weight"] < 0
            or (scored[0]["manual_weight"] == 0 and scored[0]["is_blurry"] and scored[0]["ai_score"] < 38.0)
        )
        picked_indices = [] if singleton_reject else [0]
    else:
        target_k = max(1, min(keep_per_group, n))
        boosted_pool = [i for i, s in enumerate(scored) if s["manual_weight"] > 0.5]
        boosted_pool.sort(key=lambda i: (scored[i]["manual_weight"], scored[i]["ai_score"]), reverse=True)

        clean_pool = [
            i
            for i, s in enumerate(scored)
            if i not in boosted_pool and s["manual_weight"] >= -0.5 and not s["is_blurry"] and s["blink_status"] != "closed"
        ]
        fallback_pool = [
            i for i in range(n) if i not in boosted_pool and i not in clean_pool
        ]
        clean_pool.sort(key=lambda i: scored[i]["ai_score"], reverse=True)
        fallback_pool.sort(key=lambda i: scored[i]["ai_score"], reverse=True)

        picked_indices: list[int] = list(boosted_pool[:target_k])
        remaining_clean = list(clean_pool)
        while len(picked_indices) < target_k and remaining_clean:
            if not picked_indices:
                best_i = remaining_clean.pop(0)
                picked_indices.append(best_i)
                continue
            best_i = -1
            best_mmr = -1e9
            for cand in remaining_clean:
                c_it = scored[cand]
                max_sim = max(
                    _pair_similarity(
                        c_it["emb"],
                        c_it["dhash_int"],
                        c_it["hist"],
                        scored[p]["emb"],
                        scored[p]["dhash_int"],
                        scored[p]["hist"],
                    )
                    for p in picked_indices
                )
                mmr = c_it["ai_score"] - 6.0 * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_i = cand
            remaining_clean.remove(best_i)
            picked_indices.append(best_i)

        # If fewer than target_k clean shots exist, fill from highest-scoring remaining shots
        while len(picked_indices) < target_k and fallback_pool:
            picked_indices.append(fallback_pool.pop(0))

    picked_set = set(picked_indices)
    unpicked = [i for i in range(n) if i not in picked_set]
    unpicked.sort(key=lambda i: scored[i]["ai_score"], reverse=True)
    ordered_indices = picked_indices + unpicked

    results: list[dict[str, Any]] = []
    for rank_idx, orig_i in enumerate(ordered_indices, start=1):
        item = scored[orig_i]
        ai_decision = "keep" if orig_i in picked_set else "reject"
        if respect_locks and int(item.get("user_locked", 0)) == 1:
            final_decision = item["decision"]
            user_locked = 1
        else:
            final_decision = ai_decision
            user_locked = 0

        results.append(
            {
                **item,
                "ai_rank": rank_idx,
                "decision": final_decision,
                "user_locked": user_locked,
            }
        )
    return results


def cluster_and_score(
    photos: list[dict[str, Any]],
    keep_per_group: int = 2,
    similarity_threshold: float = 0.78,
    time_window_sec: float = 90.0,
    mode: str = "hybrid",
    respect_locks: bool = True,
    max_group_size: int = 20,
    weights: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Cluster active photos into burst/scene groups, score each group, and pick Top-K.
    Returns (photo_updates_for_db, group_rows_for_db).
    """
    if not photos:
        return [], []

    prepared: list[dict[str, Any]] = []
    for p in photos:
        prepared.append(
            {
                **p,
                "emb": _decode_vec(p.get("embedding"), 1024),
                "dhash_int": _decode_dhash(p.get("dhash", "")),
                "hist": _decode_vec(p.get("color_hist"), 48),
            }
        )

    prepared.sort(key=lambda x: (float(x["capture_ts"]), x["primary_rel_path"]))

    if mode == "visual":
        raw_clusters = _cluster_visual_only(
            prepared, similarity_threshold, max_group_size=max_group_size
        )
    else:
        raw_clusters = _cluster_hybrid(
            prepared,
            similarity_threshold,
            time_window_sec,
            max_group_size=max_group_size,
        )

    # Sort clusters chronologically by earliest photo
    raw_clusters.sort(key=lambda cl: min(float(prepared[i]["capture_ts"]) for i in cl))

    photo_updates: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []

    for gid, member_indices in enumerate(raw_clusters, start=1):
        group_items = [prepared[i] for i in member_indices]
        ranked_items = score_and_select_group(
            group_items,
            keep_per_group=keep_per_group,
            respect_locks=respect_locks,
            weights=weights,
        )

        kept_count = 0
        rejected_count = 0
        total_bytes = 0
        reclaim_bytes = 0
        has_blink_issue = 0
        has_blur_issue = 0
        times = [float(r["capture_ts"]) for r in ranked_items]
        cover_photo_id = ranked_items[0]["id"]

        for r in ranked_items:
            fsize = int(r["file_size"])
            total_bytes += fsize
            if r["decision"] == "keep":
                kept_count += 1
            else:
                rejected_count += 1
                reclaim_bytes += fsize
            if r["blink_status"] in ("closed", "half"):
                has_blink_issue = 1
            if r["is_blurry"]:
                has_blur_issue = 1

            photo_updates.append(
                {
                    "id": r["id"],
                    "group_id": gid,
                    "ai_rank": r["ai_rank"],
                    "ai_score": r["ai_score"],
                    "group_sharpness": r["group_sharpness"],
                    "tags_json": json.dumps(r["tags"], ensure_ascii=False),
                    "decision": r["decision"],
                    "user_locked": r["user_locked"],
                }
            )

        group_rows.append(
            {
                "group_id": gid,
                "photo_count": len(ranked_items),
                "kept_count": kept_count,
                "rejected_count": rejected_count,
                "total_bytes": total_bytes,
                "reclaim_bytes": reclaim_bytes,
                "start_ts": min(times) if times else 0.0,
                "end_ts": max(times) if times else 0.0,
                "has_blink_issue": has_blink_issue,
                "has_blur_issue": has_blur_issue,
                "reviewed": 0,
                "cover_photo_id": cover_photo_id,
            }
        )

    return photo_updates, group_rows
