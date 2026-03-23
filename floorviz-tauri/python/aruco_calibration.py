from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np


EMERGENCY_FALLBACK_MARKER_SIZE_MM = 30.0
EMERGENCY_FALLBACK_GAP_MM = 60.0
EMERGENCY_FALLBACK_ARUCO_DICT = "DICT_4X4_50"
EMERGENCY_FALLBACK_EXPECTED_MARKERS = 4


def _resolve_aruco_dictionary(dict_name: str) -> cv2.aruco.Dictionary:
    """Resolve ArUco dictionary name for OpenCV 4 APIs."""
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV aruco module is not available.")

    dict_id = getattr(cv2.aruco, dict_name, None)
    if dict_id is None:
        raise ValueError(f"Unknown ArUco dictionary: {dict_name}")

    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.Dictionary_get(dict_id)


def _payload_float(payload: dict, key: str, fallback: float) -> float:
    if key in payload:
        return float(payload[key])
    return float(fallback)


def _payload_int(payload: dict, key: str, fallback: int) -> int:
    if key in payload:
        return int(payload[key])
    return int(fallback)


def _payload_str(payload: dict, key: str, fallback: str) -> str:
    if key in payload:
        return str(payload[key])
    return str(fallback)


def _create_detector_parameters() -> cv2.aruco.DetectorParameters:
    """Create detector parameters with OpenCV compatibility."""
    if hasattr(cv2.aruco, "DetectorParameters"):
        return cv2.aruco.DetectorParameters()
    return cv2.aruco.DetectorParameters_create()


def _detect_markers(
    frame_bgr: np.ndarray,
    aruco_dict_name: str,
) -> tuple[list[np.ndarray], Optional[np.ndarray], list[np.ndarray]]:
    dictionary = _resolve_aruco_dictionary(aruco_dict_name)
    detector_params = _create_detector_parameters()

    # New API (OpenCV >= 4.7)
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
        corners, ids, rejected = detector.detectMarkers(frame_bgr)
        return corners, ids, rejected

    # Legacy API
    corners, ids, rejected = cv2.aruco.detectMarkers(
        frame_bgr,
        dictionary,
        parameters=detector_params,
    )
    return corners, ids, rejected


def _interior_angles_deg_at_corners(pts: np.ndarray) -> list[float]:
    """
    Interior angles at each vertex (degrees), image space.
    pts: (4,2), same order as OpenCV (tl, tr, br, bl).
    """
    angles: list[float] = []
    for i in range(4):
        p = pts[i]
        p_prev = pts[(i - 1) % 4]
        p_next = pts[(i + 1) % 4]
        v1 = p_prev - p
        v2 = p_next - p
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            angles.append(float("nan"))
            continue
        cos_a = float(np.dot(v1, v2) / (n1 * n2))
        cos_a = max(-1.0, min(1.0, cos_a))
        angles.append(float(np.degrees(np.arccos(cos_a))))
    return angles


def _marker_geometry_image_px(pts: np.ndarray) -> dict[str, Any]:
    """
    Sizes in pixels before homography: axis-aligned bbox, edge lengths, mean edge.
    pts: (4,2) float32/float64.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    xs = pts[:, 0]
    ys = pts[:, 1]
    bbox_w = float(np.max(xs) - np.min(xs))
    bbox_h = float(np.max(ys) - np.min(ys))
    edges: list[float] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        edges.append(float(np.linalg.norm(p1 - p0)))
    mean_edge = float(np.mean(edges)) if edges else 0.0
    angles_deg = _interior_angles_deg_at_corners(pts)
    center = pts.mean(axis=0)
    return {
        "bbox_width_px": round(bbox_w, 3),
        "bbox_height_px": round(bbox_h, 3),
        "edges_px": [round(e, 3) for e in edges],
        "mean_edge_px": round(mean_edge, 3),
        "angles_deg": [round(a, 2) if np.isfinite(a) else None for a in angles_deg],
        "center_px": [round(float(center[0]), 3), round(float(center[1]), 3)],
    }


def _markers_json_from_detection(corners: list[np.ndarray], ids: np.ndarray) -> list[dict[str, Any]]:
    """Serialize detected markers: corners, angles, sizes in px (before homography)."""
    # Порядок углов как в OpenCV: tl, tr, br, bl
    corners_order = ["tl", "tr", "br", "bl"]
    out: list[dict[str, Any]] = []
    for i in range(len(ids)):
        pts = np.asarray(corners[i], dtype=np.float32).reshape(4, 2)
        geom = _marker_geometry_image_px(pts)
        corners_list = pts.tolist()
        item: dict[str, Any] = {
            "id": int(ids.flatten()[i]),
            "corners": corners_list,
            "corners_order": corners_order,
            **geom,
        }
        # Явные координаты углов по именам (удобно для UI)
        item["corners_named"] = {
            corners_order[j]: [round(float(corners_list[j][0]), 3), round(float(corners_list[j][1]), 3)]
            for j in range(4)
        }
        out.append(item)
    return out


def _marker_centers(corners: list[np.ndarray], ids: np.ndarray) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    for i, marker_id in enumerate(ids.flatten().tolist()):
        pts = np.asarray(corners[i], dtype=np.float32).reshape(4, 2)
        center = pts.mean(axis=0)
        markers.append(
            {
                "id": int(marker_id),
                "corners": pts,
                "center": center,
            }
        )
    return markers


def _order_markers_clockwise_from_top_left(markers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return markers ordered as TL, TR, BR, BL based on center coordinates."""
    sorted_by_y = sorted(markers, key=lambda m: float(m["center"][1]))
    top = sorted(sorted_by_y[:2], key=lambda m: float(m["center"][0]))
    bottom = sorted(sorted_by_y[2:], key=lambda m: float(m["center"][0]))

    tl = top[0]
    tr = top[1]
    bl = bottom[0]
    br = bottom[1]
    return [tl, tr, br, bl]


def _build_world_points_mm(marker_size_mm: float, gap_mm: float) -> np.ndarray:
    """
    Build world points for marker centers in a 2x2 layout.

    Assumed order: TL, TR, BR, BL.
    Distance between neighboring marker centers is marker_size_mm + gap_mm.
    """
    spacing = float(marker_size_mm + gap_mm)
    return np.array(
        [
            [0.0, 0.0],          # TL
            [spacing, 0.0],      # TR
            [spacing, spacing],  # BR
            [0.0, spacing],      # BL
        ],
        dtype=np.float32,
    )


def _build_world_corners_mm_ordered(marker_size_mm: float, gap_mm: float) -> np.ndarray:
    """
    16 точек в мм: 4 маркера в порядке TL, TR, BR, BL (как ordered), в каждом углы OpenCV: tl, tr, br, bl.
    Ось x вправо, y вниз (как в изображении).
    """
    half = float(marker_size_mm) / 2.0
    spacing = float(marker_size_mm + gap_mm)
    centers = [
        (0.0, 0.0),
        (spacing, 0.0),
        (spacing, spacing),
        (0.0, spacing),
    ]
    world_pts: list[list[float]] = []
    for cx, cy in centers:
        world_pts.append([cx - half, cy - half])
        world_pts.append([cx + half, cy - half])
        world_pts.append([cx + half, cy + half])
        world_pts.append([cx - half, cy + half])
    return np.array(world_pts, dtype=np.float32)


def _reorder_corners_to_image_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """
    Reorder 4 corners from OpenCV's canonical marker order to image-space
    tl, tr, br, bl based on actual pixel positions.

    OpenCV ArUco returns corners in marker's own canonical orientation which
    depends on how the marker is physically placed. This function assigns
    roles by displacement from the marker center:
      tl = left+up, tr = right+up, br = right+down, bl = left+down.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx, cy = pts.mean(axis=0)
    best = [None, None, None, None]  # tl, tr, br, bl
    scores = [
        lambda dx, dy: (-dx - dy),   # tl: most left+up
        lambda dx, dy: ( dx - dy),   # tr: most right+up
        lambda dx, dy: ( dx + dy),   # br: most right+down
        lambda dx, dy: (-dx + dy),   # bl: most left+down
    ]
    for role_idx, score_fn in enumerate(scores):
        best_score = -1e18
        for j in range(4):
            s = score_fn(pts[j, 0] - cx, pts[j, 1] - cy)
            if s > best_score:
                best_score = s
                best[role_idx] = j
    return pts[best]


def _stack_ordered_corners_image(ordered: list[dict[str, Any]]) -> np.ndarray:
    rows = []
    for m in ordered:
        pts = np.asarray(m["corners"], dtype=np.float32).reshape(4, 2)
        rows.append(_reorder_corners_to_image_tl_tr_br_bl(pts))
    return np.vstack(rows)


def _seg_len_mm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def _evaluate_homography_in_world_mm(
    H_i2w: np.ndarray,
    ordered_markers: list[dict[str, Any]],
    marker_size_mm: float,
    spacing_mm: float,
    method_name: str,
) -> dict[str, Any]:
    """
    Переводит углы маркеров в world и сравнивает с моделью (размер маркера, расстояние между центрами).
    """
    H = np.asarray(H_i2w, dtype=np.float64)
    all_img = _stack_ordered_corners_image(ordered_markers).reshape(-1, 1, 2).astype(np.float32)
    pts_w = cv2.perspectiveTransform(all_img, H).reshape(-1, 2)

    roles = ["TL", "TR", "BR", "BL"]
    per_marker: list[dict[str, Any]] = []
    centers_w: list[np.ndarray] = []

    for i in range(4):
        wc = pts_w[i * 4 : (i + 1) * 4]
        w0, w1, w2, w3 = wc[0], wc[1], wc[2], wc[3]
        width_mm = 0.5 * (_seg_len_mm(w0, w1) + _seg_len_mm(w3, w2))
        height_mm = 0.5 * (_seg_len_mm(w0, w3) + _seg_len_mm(w1, w2))
        ctr = wc.mean(axis=0)
        centers_w.append(ctr.copy())
        e_w = width_mm - marker_size_mm
        e_h = height_mm - marker_size_mm
        per_marker.append(
            {
                "marker_role": roles[i],
                "marker_id": int(ordered_markers[i]["id"]),
                "corners_world_mm": [[round(float(x), 5) for x in row] for row in wc.tolist()],
                "center_world_mm": [round(float(ctr[0]), 5), round(float(ctr[1]), 5)],
                "width_mm": round(width_mm, 5),
                "height_mm": round(height_mm, 5),
                "expected_width_mm": round(marker_size_mm, 5),
                "expected_height_mm": round(marker_size_mm, 5),
                "error_width_mm": round(e_w, 5),
                "error_height_mm": round(e_h, 5),
            }
        )

    pair_defs = [
        ("TL_to_TR_centers", 0, 1),
        ("TL_to_BL_centers", 0, 3),
        ("TR_to_BR_centers", 1, 2),
        ("BL_to_BR_centers", 3, 2),
    ]
    center_distances: list[dict[str, Any]] = []
    for name, ia, ib in pair_defs:
        d = _seg_len_mm(centers_w[ia], centers_w[ib])
        err = d - spacing_mm
        center_distances.append(
            {
                "pair": name,
                "distance_mm": round(d, 5),
                "expected_mm": round(spacing_mm, 5),
                "error_mm": round(err, 5),
            }
        )

    errs_w = [abs(m["error_width_mm"]) for m in per_marker]
    errs_h = [abs(m["error_height_mm"]) for m in per_marker]
    errs_d = [abs(x["error_mm"]) for x in center_distances]

    summary = {
        "method": method_name,
        "mean_abs_error_width_mm": round(float(np.mean(errs_w)), 6) if errs_w else None,
        "mean_abs_error_height_mm": round(float(np.mean(errs_h)), 6) if errs_h else None,
        "mean_abs_error_center_distance_mm": round(float(np.mean(errs_d)), 6) if errs_d else None,
        "rms_error_width_mm": round(
            float(np.sqrt(np.mean(np.square([m["error_width_mm"] for m in per_marker])))),
            6,
        )
        if per_marker
        else None,
        "rms_error_height_mm": round(
            float(np.sqrt(np.mean(np.square([m["error_height_mm"] for m in per_marker])))),
            6,
        )
        if per_marker
        else None,
        "rms_error_center_distance_mm": round(
            float(np.sqrt(np.mean(np.square([x["error_mm"] for x in center_distances])))),
            6,
        )
        if center_distances
        else None,
    }

    return {
        "per_marker": per_marker,
        "center_distances_mm": center_distances,
        "summary": summary,
    }


def _compare_evaluations(ev_c: dict[str, Any], ev_k: dict[str, Any]) -> dict[str, Any]:
    """Сравнение H по центрам vs H по углам по метрикам summary."""
    sc = ev_c.get("summary") or {}
    sk = ev_k.get("summary") or {}

    def pick(d: dict[str, Any], k: str) -> Optional[float]:
        v = d.get(k)
        return float(v) if v is not None and isinstance(v, (int, float)) else None

    metrics = [
        "mean_abs_error_width_mm",
        "mean_abs_error_height_mm",
        "mean_abs_error_center_distance_mm",
        "rms_error_width_mm",
        "rms_error_height_mm",
        "rms_error_center_distance_mm",
    ]
    by_metric: dict[str, Any] = {}
    wins_centers = 0
    wins_corners = 0
    for m in metrics:
        vc, vk = pick(sc, m), pick(sk, m)
        if vc is None and vk is None:
            by_metric[m] = {"winner": None, "from_centers": None, "from_corners": None}
            continue
        if vc is None:
            by_metric[m] = {"winner": "from_corners", "from_centers": vc, "from_corners": vk}
            wins_corners += 1
            continue
        if vk is None:
            by_metric[m] = {"winner": "from_centers", "from_centers": vc, "from_corners": vk}
            wins_centers += 1
            continue
        if vc < vk - 1e-9:
            w = "from_centers"
            wins_centers += 1
        elif vk < vc - 1e-9:
            w = "from_corners"
            wins_corners += 1
        else:
            w = "tie"
        by_metric[m] = {"winner": w, "from_centers": vc, "from_corners": vk}

    overall = "tie"
    if wins_centers > wins_corners:
        overall = "from_centers_better_on_more_metrics"
    elif wins_corners > wins_centers:
        overall = "from_corners_better_on_more_metrics"

    return {
        "by_metric_lower_is_better": by_metric,
        "score_from_centers_wins": wins_centers,
        "score_from_corners_wins": wins_corners,
        "overall": overall,
        "note": "Для каждой метрики выигрывает метод с меньшей ошибкой (|error| или RMS).",
    }


def _build_pixel_data_summary(
    ordered: list[dict[str, Any]],
    markers_json: list[dict[str, Any]],
    marker_size_mm: float,
    gap_mm: float,
) -> dict[str, Any]:
    spacing = float(marker_size_mm + gap_mm)
    roles = ["TL", "TR", "BR", "BL"]
    by_id = {m["id"]: m for m in markers_json}
    ordered_px = []
    for i, om in enumerate(ordered):
        mid = int(om["id"])
        mj = by_id.get(mid, {})
        ordered_px.append(
            {
                "marker_role": roles[i],
                "marker_id": mid,
                "size_in_image_px": {
                    "bbox_width_px": mj.get("bbox_width_px"),
                    "bbox_height_px": mj.get("bbox_height_px"),
                    "mean_edge_px": mj.get("mean_edge_px"),
                    "edges_px": mj.get("edges_px"),
                },
            }
        )
    return {
        "markers_ordered": ordered_px,
        "expected_geometry_mm": {
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "center_spacing_mm": round(spacing, 5),
        },
    }


def _compute_homographies_and_eval(
    ordered: list[dict[str, Any]],
    marker_size_mm: float,
    gap_mm: float,
) -> dict[str, Any]:
    """Compute H from centers, H from corners, evaluate both, compare."""
    spacing_mm = float(marker_size_mm + gap_mm)
    world_points = _build_world_points_mm(marker_size_mm, gap_mm)
    world16 = _build_world_corners_mm_ordered(marker_size_mm, gap_mm)

    image_points = np.array([m["center"] for m in ordered], dtype=np.float32)
    img16 = _stack_ordered_corners_image(ordered).astype(np.float32)

    h_i2w_c, _ = cv2.findHomography(image_points, world_points, method=0)
    h_w2i_c, _ = cv2.findHomography(world_points, image_points, method=0)

    h_i2w_k, _ = cv2.findHomography(img16, world16, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if h_i2w_k is None:
        h_i2w_k, _ = cv2.findHomography(img16, world16, method=0)
    h_w2i_k = None
    if h_i2w_k is not None:
        h_w2i_k, _ = cv2.findHomography(world16, img16, method=0)

    centers_ok = h_i2w_c is not None and h_w2i_c is not None
    ev_c = ev_k = comparison = None
    if centers_ok:
        ev_c = _evaluate_homography_in_world_mm(
            h_i2w_c, ordered, marker_size_mm, spacing_mm, "from_centers"
        )
        if h_i2w_k is not None:
            ev_k = _evaluate_homography_in_world_mm(
                h_i2w_k, ordered, marker_size_mm, spacing_mm, "from_corners"
            )
            comparison = _compare_evaluations(ev_c, ev_k)

    return {
        "centers_ok": centers_ok,
        "image_points_centers": image_points,
        "image_points_corners": img16,
        "world_points_centers": world_points,
        "world_points_corners": world16,
        "h_i2w_c": h_i2w_c,
        "h_w2i_c": h_w2i_c,
        "h_i2w_k": h_i2w_k,
        "h_w2i_k": h_w2i_k,
        "ev_c": ev_c,
        "ev_k": ev_k,
        "comparison": comparison,
    }


def _calibrate_from_frame(
    frame: np.ndarray,
    marker_size_mm: float,
    gap_mm: float,
    aruco_dict_name: str,
    expected_markers: int,
) -> Dict[str, Any]:
    """detectMarkers(frame) → homography (centers + corners) + evaluation."""
    corners, ids, _ = _detect_markers(frame, aruco_dict_name)
    markers_json = _markers_json_from_detection(corners, ids) if ids is not None else []

    base_meta: dict[str, Any] = {
        "markers": markers_json,
        "marker_size_mm": float(marker_size_mm),
        "gap_mm": float(gap_mm),
        "first_frame_size": [int(frame.shape[1]), int(frame.shape[0])],
    }

    if ids is None or len(ids) < expected_markers:
        detected_ids = [] if ids is None else [int(v) for v in ids.flatten().tolist()]
        return {
            "ok": False,
            "message": f"Detected {len(detected_ids)} markers, expected {expected_markers}.",
            "pixel_data": None,
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "homography_image_to_world_from_centers": None,
            "homography_world_to_image_from_centers": None,
            "homography_image_to_world_from_corners": None,
            "homography_world_to_image_from_corners": None,
            "evaluation": None,
            "detected_ids": detected_ids,
            "ordered_ids_tl_tr_br_bl": None,
            "image_points_px_tl_tr_br_bl": None,
            "world_points_mm_tl_tr_br_bl": None,
            "image_points_corners_px": None,
            "world_points_corners_mm": None,
            **base_meta,
        }

    marker_data = _marker_centers(corners, ids)
    marker_data = marker_data[:expected_markers]
    ordered = _order_markers_clockwise_from_top_left(marker_data)

    pixel_data = _build_pixel_data_summary(ordered, markers_json, marker_size_mm, gap_mm)

    raw = _compute_homographies_and_eval(ordered, marker_size_mm, gap_mm)

    if not raw["centers_ok"]:
        return {
            "ok": False,
            "message": "Failed to compute homography (centers).",
            "pixel_data": pixel_data,
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "homography_image_to_world_from_centers": None,
            "homography_world_to_image_from_centers": None,
            "homography_image_to_world_from_corners": None,
            "homography_world_to_image_from_corners": None,
            "evaluation": None,
            "detected_ids": [int(m["id"]) for m in marker_data],
            "ordered_ids_tl_tr_br_bl": [int(m["id"]) for m in ordered],
            "image_points_px_tl_tr_br_bl": raw["image_points_centers"].tolist(),
            "world_points_mm_tl_tr_br_bl": raw["world_points_centers"].tolist(),
            "image_points_corners_px": raw["image_points_corners"].reshape(-1, 2).tolist(),
            "world_points_corners_mm": raw["world_points_corners"].reshape(-1, 2).tolist(),
            **base_meta,
        }

    return {
        "ok": True,
        "message": "Homography computed successfully.",
        "pixel_data": pixel_data,
        "homography_image_to_world": raw["h_i2w_c"].tolist(),
        "homography_world_to_image": raw["h_w2i_c"].tolist(),
        "homography_image_to_world_from_centers": raw["h_i2w_c"].tolist(),
        "homography_world_to_image_from_centers": raw["h_w2i_c"].tolist(),
        "homography_image_to_world_from_corners": None if raw["h_i2w_k"] is None else raw["h_i2w_k"].tolist(),
        "homography_world_to_image_from_corners": None if raw["h_w2i_k"] is None else raw["h_w2i_k"].tolist(),
        "evaluation": {
            "from_centers": raw["ev_c"],
            "from_corners": raw["ev_k"],
            "comparison": raw["comparison"],
        },
        "detected_ids": [int(v) for v in ids.flatten().tolist()],
        "ordered_ids_tl_tr_br_bl": [int(m["id"]) for m in ordered],
        "image_points_px_tl_tr_br_bl": raw["image_points_centers"].tolist(),
        "world_points_mm_tl_tr_br_bl": raw["world_points_centers"].tolist(),
        "image_points_corners_px": raw["image_points_corners"].reshape(-1, 2).tolist(),
        "world_points_corners_mm": raw["world_points_corners"].reshape(-1, 2).tolist(),
        **base_meta,
    }


def _metrics_for_aggregate(result: dict[str, Any]) -> dict[str, float]:
    """Скалярные метрики из одного успешного кадра для последующей агрегации min/max/mean/range."""
    out: dict[str, float] = {}
    if not result.get("ok"):
        return out

    ev = result.get("evaluation") or {}
    for src in ("from_centers", "from_corners"):
        part = ev.get(src) or {}
        summ = part.get("summary") or {}
        for k, v in summ.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{src}.summary.{k}"] = float(v)
        for pm in part.get("per_marker") or []:
            role = str(pm.get("marker_role", "?"))
            if pm.get("width_mm") is not None:
                out[f"{src}.per_marker.{role}.width_mm"] = float(pm["width_mm"])
            if pm.get("height_mm") is not None:
                out[f"{src}.per_marker.{role}.height_mm"] = float(pm["height_mm"])
            cw = pm.get("center_world_mm")
            if isinstance(cw, (list, tuple)) and len(cw) >= 2:
                out[f"{src}.per_marker.{role}.center_world_x_mm"] = float(cw[0])
                out[f"{src}.per_marker.{role}.center_world_y_mm"] = float(cw[1])
        for cd in part.get("center_distances_mm") or []:
            pair = str(cd.get("pair", "?"))
            if cd.get("distance_mm") is not None:
                out[f"{src}.center_dist_mm.{pair}"] = float(cd["distance_mm"])

    px = result.get("pixel_data") or {}
    for m in px.get("markers_ordered") or []:
        role = str(m.get("marker_role", "?"))
        sz = m.get("size_in_image_px") or {}
        for k in ("mean_edge_px", "bbox_width_px", "bbox_height_px"):
            if sz.get(k) is not None:
                out[f"pixel.{role}.{k}"] = float(sz[k])

    img_pts = result.get("image_points_px_tl_tr_br_bl") or []
    roles = ("TL", "TR", "BR", "BL")
    for i, role in enumerate(roles):
        if i < len(img_pts) and isinstance(img_pts[i], (list, tuple)) and len(img_pts[i]) >= 2:
            out[f"image_center_px.{role}.x"] = float(img_pts[i][0])
            out[f"image_center_px.{role}.y"] = float(img_pts[i][1])

    ipc = result.get("image_points_corners_px") or []
    for i, xy in enumerate(ipc):
        if isinstance(xy, (list, tuple)) and len(xy) >= 2:
            out[f"image_corner_px.{i}.x"] = float(xy[0])
            out[f"image_corner_px.{i}.y"] = float(xy[1])

    wmm = result.get("world_points_corners_mm") or []
    for i, xy in enumerate(wmm):
        if isinstance(xy, (list, tuple)) and len(xy) >= 2:
            out[f"world_corner_mm.{i}.x"] = float(xy[0])
            out[f"world_corner_mm.{i}.y"] = float(xy[1])

    return out


def _aggregate_numeric_series(rows: list[dict[str, float]]) -> dict[str, Any]:
    """По списку flat-словарей метрик: min, max, mean, range (max-min) для каждого ключа."""
    if not rows:
        return {"keys": [], "by_key": {}}

    all_keys: set[str] = set()
    for r in rows:
        all_keys.update(r.keys())
    by_key: dict[str, Any] = {}
    for key in sorted(all_keys):
        vals = [r[key] for r in rows if key in r and np.isfinite(r[key])]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mn = float(np.min(arr))
        mx = float(np.max(arr))
        by_key[key] = {
            "min": round(mn, 6),
            "max": round(mx, 6),
            "mean": round(float(np.mean(arr)), 6),
            "range": round(mx - mn, 6),
            "count": len(vals),
        }
    return {"keys": list(by_key.keys()), "by_key": by_key}


def calibrate_video_sampled_frames(
    video_path: str | Path,
    marker_size_mm: float = EMERGENCY_FALLBACK_MARKER_SIZE_MM,
    gap_mm: float = EMERGENCY_FALLBACK_GAP_MM,
    aruco_dict_name: str = EMERGENCY_FALLBACK_ARUCO_DICT,
    expected_markers: int = EMERGENCY_FALLBACK_EXPECTED_MARKERS,
    frame_stride: int = 10,
) -> Dict[str, Any]:
    """
    Для каждого кадра с индексом 0, frame_stride, 2*frame_stride, ... — вызов _calibrate_from_frame.
    Возвращает JSON с результатами по кадрам и агрегатами по всем успешным кадрам.
    """
    path = Path(video_path)
    if not path.is_file():
        return {
            "ok": False,
            "message": f"Video file not found: {path}",
            "video_path": str(path),
            "frame_stride": int(frame_stride),
            "frames": [],
            "aggregate": None,
        }

    stride = max(1, int(frame_stride))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "ok": False,
            "message": f"Cannot open video: {path}",
            "video_path": str(path),
            "frame_stride": stride,
            "frames": [],
            "aggregate": None,
        }

    total_guess = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames_out: list[dict[str, Any]] = []
    metric_rows: list[dict[str, float]] = []

    idx = 0
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        one = _calibrate_from_frame(
            frame=frame,
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
        )
        entry: dict[str, Any] = {
            "frame_index": idx,
            "result": one,
        }
        if one.get("ok"):
            entry["metrics_flat"] = _metrics_for_aggregate(one)
            metric_rows.append(entry["metrics_flat"])

        frames_out.append(entry)

        idx += stride
        if total_guess > 0 and idx >= total_guess:
            break

    cap.release()

    agg = _aggregate_numeric_series(metric_rows)
    ok_any = any((f["result"].get("ok") for f in frames_out))

    return {
        "ok": ok_any,
        "message": f"Sampled {len(frames_out)} frame(s) (stride={stride}).",
        "video_path": str(path.resolve()),
        "frame_stride": stride,
        "video_frame_count_reported": total_guess,
        "frames_sampled": len(frames_out),
        "marker_size_mm": float(marker_size_mm),
        "gap_mm": float(gap_mm),
        "frames": frames_out,
        "aggregate": agg,
    }


def calibrate_videos_sampled_batch(
    video_paths: list[str | Path],
    marker_size_mm: float = EMERGENCY_FALLBACK_MARKER_SIZE_MM,
    gap_mm: float = EMERGENCY_FALLBACK_GAP_MM,
    aruco_dict_name: str = EMERGENCY_FALLBACK_ARUCO_DICT,
    expected_markers: int = EMERGENCY_FALLBACK_EXPECTED_MARKERS,
    frame_stride: int = 10,
) -> Dict[str, Any]:
    """Несколько видео: для каждого — calibrate_video_sampled_frames, плюс aggregate_all_videos по всем успешным кадрам."""
    paths = [Path(p) for p in video_paths]
    stride = max(1, int(frame_stride))
    videos: list[dict[str, Any]] = []
    all_metric_rows: list[dict[str, float]] = []

    for p in paths:
        one = calibrate_video_sampled_frames(
            video_path=p,
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
            frame_stride=stride,
        )
        videos.append(one)
        for fr in one.get("frames") or []:
            if fr.get("result", {}).get("ok") and fr.get("metrics_flat"):
                all_metric_rows.append(fr["metrics_flat"])

    agg_all = _aggregate_numeric_series(all_metric_rows)
    ok_any = any(bool(v.get("ok")) for v in videos)

    return {
        "ok": ok_any,
        "message": f"Processed {len(videos)} video(s), stride={stride}.",
        "frame_stride": stride,
        "marker_size_mm": float(marker_size_mm),
        "gap_mm": float(gap_mm),
        "videos": videos,
        "aggregate_all_videos": agg_all,
    }


def calibrate_from_video_first_frame(
    video_path: str | Path,
    marker_size_mm: float = EMERGENCY_FALLBACK_MARKER_SIZE_MM,
    gap_mm: float = EMERGENCY_FALLBACK_GAP_MM,
    aruco_dict_name: str = EMERGENCY_FALLBACK_ARUCO_DICT,
    expected_markers: int = EMERGENCY_FALLBACK_EXPECTED_MARKERS,
    output_homography_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Detect ArUco markers on the first frame and compute homography."""
    path = Path(video_path)
    if not path.exists():
        return {
            "ok": False,
            "message": f"Video file not found: {path}",
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "detected_ids": [],
            "ordered_ids_tl_tr_br_bl": None,
            "image_points_px_tl_tr_br_bl": None,
            "world_points_mm_tl_tr_br_bl": None,
            "markers": [],
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "first_frame_size": None,
        }

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "ok": False,
            "message": f"Cannot open video: {path}",
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "detected_ids": [],
            "ordered_ids_tl_tr_br_bl": None,
            "image_points_px_tl_tr_br_bl": None,
            "world_points_mm_tl_tr_br_bl": None,
            "markers": [],
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "first_frame_size": None,
        }

    try:
        ok, frame = cap.read()
    finally:
        cap.release()

    if not ok or frame is None:
        return {
            "ok": False,
            "message": "Failed to read first frame.",
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "detected_ids": [],
            "ordered_ids_tl_tr_br_bl": None,
            "image_points_px_tl_tr_br_bl": None,
            "world_points_mm_tl_tr_br_bl": None,
            "markers": [],
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "first_frame_size": None,
        }

    result = _calibrate_from_frame(
        frame=frame,
        marker_size_mm=marker_size_mm,
        gap_mm=gap_mm,
        aruco_dict_name=aruco_dict_name,
        expected_markers=expected_markers,
    )

    if result["ok"] and output_homography_path is not None:
        out_path = Path(output_homography_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        h_i2w = np.asarray(result["homography_image_to_world"], dtype=np.float64)
        h_w2i = np.asarray(result["homography_world_to_image"], dtype=np.float64)
        image_points = np.asarray(result["image_points_px_tl_tr_br_bl"], dtype=np.float32)
        world_points = np.asarray(result["world_points_mm_tl_tr_br_bl"], dtype=np.float32)
        ordered_ids = np.asarray(result["ordered_ids_tl_tr_br_bl"], dtype=np.int32)
        save_kw: dict[str, Any] = {
            "homography_image_to_world": h_i2w,
            "homography_world_to_image": h_w2i,
            "homography_image_to_world_from_centers": h_i2w,
            "homography_world_to_image_from_centers": h_w2i,
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "ordered_ids": ordered_ids,
            "image_points_px": image_points,
            "world_points_mm": world_points,
        }
        hk = result.get("homography_image_to_world_from_corners")
        wk = result.get("homography_world_to_image_from_corners")
        if hk is not None:
            save_kw["homography_image_to_world_from_corners"] = np.asarray(hk, dtype=np.float64)
        if wk is not None:
            save_kw["homography_world_to_image_from_corners"] = np.asarray(wk, dtype=np.float64)
        ipc = result.get("image_points_corners_px")
        wcm = result.get("world_points_corners_mm")
        if ipc is not None:
            save_kw["image_points_corners_px"] = np.asarray(ipc, dtype=np.float32)
        if wcm is not None:
            save_kw["world_points_corners_mm"] = np.asarray(wcm, dtype=np.float32)
        np.savez(str(out_path), **save_kw)

    if result["ok"]:
        result["message"] = "Homography computed successfully from first frame."
    return result


def calibrate_from_image_path(
    image_path: str | Path,
    marker_size_mm: float = EMERGENCY_FALLBACK_MARKER_SIZE_MM,
    gap_mm: float = EMERGENCY_FALLBACK_GAP_MM,
    aruco_dict_name: str = EMERGENCY_FALLBACK_ARUCO_DICT,
    expected_markers: int = EMERGENCY_FALLBACK_EXPECTED_MARKERS,
) -> Dict[str, Any]:
    path = Path(image_path)
    if not path.exists():
        return {
            "ok": False,
            "message": f"Image file not found: {path}",
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "detected_ids": [],
            "ordered_ids_tl_tr_br_bl": None,
            "image_points_px_tl_tr_br_bl": None,
            "world_points_mm_tl_tr_br_bl": None,
            "markers": [],
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "first_frame_size": None,
        }

    frame = cv2.imread(str(path))
    if frame is None:
        return {
            "ok": False,
            "message": f"Failed to read image: {path}",
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "detected_ids": [],
            "ordered_ids_tl_tr_br_bl": None,
            "image_points_px_tl_tr_br_bl": None,
            "world_points_mm_tl_tr_br_bl": None,
            "markers": [],
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "first_frame_size": None,
        }

    return _calibrate_from_frame(
        frame=frame,
        marker_size_mm=marker_size_mm,
        gap_mm=gap_mm,
        aruco_dict_name=aruco_dict_name,
        expected_markers=expected_markers,
    )


def _mean_abs_error_center_distance_mm_from_result(result: Dict[str, Any]) -> Optional[float]:
    ev = result.get("evaluation") or {}
    fc = ev.get("from_centers") or {}
    summ = fc.get("summary") or {}
    v = summ.get("mean_abs_error_center_distance_mm")
    if v is None or not isinstance(v, (int, float)):
        return None
    return float(v)


def _rewind_capture(cap: cv2.VideoCapture) -> None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)


def find_homography_for_video_analysis(
    cap: cv2.VideoCapture,
    marker_size_mm: float = EMERGENCY_FALLBACK_MARKER_SIZE_MM,
    gap_mm: float = EMERGENCY_FALLBACK_GAP_MM,
    aruco_dict_name: str = EMERGENCY_FALLBACK_ARUCO_DICT,
    expected_markers: int = EMERGENCY_FALLBACK_EXPECTED_MARKERS,
    initial_frame_count: int = 20,
    max_mean_abs_error_center_distance_mm: float = 0.01,
    laser_detector: Optional[Callable[[np.ndarray], bool]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Ищет гомографию image→world (мм) для анализа видео:
    1) Первые `initial_frame_count` кадров: среди кадров с ok-калибровкой и
       mean_abs_error_center_distance_mm <= порога выбирается кадр с минимальной MAE.
    2) Если таких нет и задан `laser_detector`: с начала видео ищется первый кадр,
       где laser_detector(frame)==True; на нём одна попытка калибровки с тем же порогом.
    В конце видео перематывается в начало (CAP_PROP_POS_FRAMES = 0).

    log_fn — опционально: строковые сообщения для cv_pipeline_log.txt (из cv_analyze_selected).
    """
    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)

    base_fail: Dict[str, Any] = {
        "ok": False,
        "homography_image_to_world": None,
        "homography_world_to_image": None,
        "calibration_frame_index": None,
        "mean_abs_error_center_distance_mm": None,
        "method": None,
        "failure_reason": None,
        "initial_frame_candidates": [],
    }

    _log(
        f"[homography] старт: initial_frame_count={initial_frame_count}, "
        f"max_mae_mm={max_mean_abs_error_center_distance_mm}, dict={aruco_dict_name}, "
        f"expected_markers={expected_markers}, laser_fallback={'да' if laser_detector else 'нет'}"
    )
    _rewind_capture(cap)
    _log("[homography] rewind → кадр 0, фаза 1: первые N кадров для ArUco+MAE")

    candidates: list[tuple[int, float, Dict[str, Any]]] = []
    for i in range(int(initial_frame_count)):
        ret, frame = cap.read()
        if not ret or frame is None:
            _log(f"[homography] фаза 1: кадр i={i} — read() не удался, конец потока")
            break
        res = _calibrate_from_frame(
            frame=frame,
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
        )
        mae = _mean_abs_error_center_distance_mm_from_result(res)
        entry = {
            "frame_index": i,
            "calibration_ok": bool(res.get("ok")),
            "mean_abs_error_center_distance_mm": mae,
            "message": res.get("message"),
        }
        base_fail["initial_frame_candidates"].append(entry)
        ok_mae = res.get("ok") and mae is not None and mae <= float(max_mean_abs_error_center_distance_mm)
        _log(
            f"[homography] фаза 1: i={i} cal_ok={bool(res.get('ok'))} mae_mm={mae} "
            f"passes_threshold={ok_mae}"
        )
        if res.get("ok") and mae is not None and mae <= float(max_mean_abs_error_center_distance_mm):
            candidates.append((i, mae, res))

    if candidates:
        # минимальная MAE, при равенстве — меньший индекс кадра
        best_i, best_mae, best_res = min(candidates, key=lambda t: (t[1], t[0]))
        _log(
            f"[homography] решение: метод=initial_frames_best_mae, выбран кадр i={best_i}, "
            f"MAE={best_mae:.6f} мм (кандидатов прошло порог: {len(candidates)})"
        )
        _rewind_capture(cap)
        _log("[homography] rewind перед возвратом (успех фазы 1)")
        return {
            "ok": True,
            "homography_image_to_world": best_res.get("homography_image_to_world"),
            "homography_world_to_image": best_res.get("homography_world_to_image"),
            "calibration_frame_index": int(best_i),
            "mean_abs_error_center_distance_mm": float(best_mae),
            "method": "initial_frames_best_mae",
            "failure_reason": None,
            "initial_frame_candidates": base_fail["initial_frame_candidates"],
            "calibration_result": best_res,
        }

    if laser_detector is not None:
        _log("[homography] фаза 1 не дала кандидатов по порогу MAE → фаза 2: поиск первого кадра с лазером")
        _rewind_capture(cap)
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                _log("[homography] фаза 2: EOF до нахождения кадра с лазером → failure no_laser_frame_found")
                _rewind_capture(cap)
                return {
                    **base_fail,
                    "failure_reason": "no_laser_frame_found",
                    "initial_frame_candidates": base_fail["initial_frame_candidates"],
                }
            if frame_idx > 0 and frame_idx % 400 == 0:
                _log(f"[homography] фаза 2: проверено кадров={frame_idx}, лазер ещё не найден")
            if laser_detector(frame):
                _log(
                    f"[homography] фаза 2: первый кадр с лазером frame_idx={frame_idx} → калибровка ArUco"
                )
                res = _calibrate_from_frame(
                    frame=frame,
                    marker_size_mm=marker_size_mm,
                    gap_mm=gap_mm,
                    aruco_dict_name=aruco_dict_name,
                    expected_markers=expected_markers,
                )
                mae = _mean_abs_error_center_distance_mm_from_result(res)
                if res.get("ok") and mae is not None and mae <= float(max_mean_abs_error_center_distance_mm):
                    _log(
                        f"[homography] решение: метод=first_laser_frame, frame_idx={frame_idx}, MAE={mae:.6f} мм"
                    )
                    _rewind_capture(cap)
                    _log("[homography] rewind перед возвратом (успех фазы 2)")
                    return {
                        "ok": True,
                        "homography_image_to_world": res.get("homography_image_to_world"),
                        "homography_world_to_image": res.get("homography_world_to_image"),
                        "calibration_frame_index": int(frame_idx),
                        "mean_abs_error_center_distance_mm": float(mae),
                        "method": "first_laser_frame",
                        "failure_reason": None,
                        "initial_frame_candidates": base_fail["initial_frame_candidates"],
                        "calibration_result": res,
                    }
                _rewind_capture(cap)
                msg = res.get("message", "")
                mae_s = f"{mae:.6f}" if mae is not None else "None"
                thr = float(max_mean_abs_error_center_distance_mm)
                _log(
                    f"[homography] фаза 2: калибровка на кадре с лазером не прошла порог: "
                    f"frame_idx={frame_idx} mae={mae_s} thr={thr} msg={msg!r}"
                )
                return {
                    **base_fail,
                    "failure_reason": "laser_frame_calibration_failed",
                    "failure_detail": (
                        f"First laser frame at index {frame_idx}: {msg} "
                        f"(mean_abs_error_center_distance_mm={mae_s}, threshold={thr})."
                    ),
                    "laser_calibration_frame_index": int(frame_idx),
                    "initial_frame_candidates": base_fail["initial_frame_candidates"],
                }
            frame_idx += 1

    _log(
        "[homography] laser_detector не задан — только фаза 1; "
        "нет кадров с MAE≤порог → no_valid_homography_in_initial_frames"
    )
    _rewind_capture(cap)
    _log("[homography] rewind перед возвратом (нет валидной гомографии)")
    return {
        **base_fail,
        "failure_reason": "no_valid_homography_in_initial_frames",
        "failure_detail": (
            f"No frame in first {initial_frame_count} passed ArUco + "
            f"mean_abs_error_center_distance_mm <= {max_mean_abs_error_center_distance_mm}."
        ),
        "initial_frame_candidates": base_fail["initial_frame_candidates"],
    }


def _run_from_stdin_payload() -> bool:
    raw = sys.stdin.read().strip()
    if not raw:
        return False

    payload = json.loads(raw)
    mode = str(payload.get("mode", "")).strip().lower()
    marker_size_mm = _payload_float(payload, "markerSizeMm", EMERGENCY_FALLBACK_MARKER_SIZE_MM)
    gap_mm = _payload_float(payload, "gapMm", EMERGENCY_FALLBACK_GAP_MM)
    expected_markers = _payload_int(payload, "expectedMarkers", EMERGENCY_FALLBACK_EXPECTED_MARKERS)
    aruco_dict_name = _payload_str(payload, "arucoDictName", EMERGENCY_FALLBACK_ARUCO_DICT)

    if mode == "image":
        image_path = payload.get("imagePath")
        if not image_path:
            raise ValueError("imagePath is required when mode='image'.")
        result = calibrate_from_image_path(
            image_path=image_path,
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
        )
    elif mode == "video_sample":
        vpaths = payload.get("videoPaths") or payload.get("video_paths")
        if not vpaths:
            raise ValueError("videoPaths is required when mode='video_sample'.")
        if isinstance(vpaths, str):
            vpaths = [vpaths]
        frame_stride = int(payload.get("frameStride", payload.get("frame_stride", 10)))
        result = calibrate_videos_sampled_batch(
            video_paths=list(vpaths),
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
            frame_stride=frame_stride,
        )
    else:
        video_path = payload.get("videoPath")
        if not video_path:
            raise ValueError("videoPath is required when mode is not 'image' or 'video_sample'.")
        output_h_path = payload.get("outputHomographyPath")
        result = calibrate_from_video_first_frame(
            video_path=video_path,
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
            output_homography_path=output_h_path,
        )

    print(json.dumps(result, ensure_ascii=True))
    return True


if __name__ == "__main__":
    try:
        if _run_from_stdin_payload():
            raise SystemExit(0)

        # Fallback manual run:
        # python aruco_calibration.py <video_path> [output_homography_npz]
        if len(sys.argv) < 2:
            print("Usage: python aruco_calibration.py <video_path> [output_homography_npz]")
            raise SystemExit(1)

        video_arg = sys.argv[1]
        output_arg = sys.argv[2] if len(sys.argv) > 2 else None
        result = calibrate_from_video_first_frame(
            video_arg,
            marker_size_mm=EMERGENCY_FALLBACK_MARKER_SIZE_MM,
            gap_mm=EMERGENCY_FALLBACK_GAP_MM,
            output_homography_path=output_arg,
        )
        print(json.dumps(result, ensure_ascii=True))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=True))
        raise SystemExit(1)
