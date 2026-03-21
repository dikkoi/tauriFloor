from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np


MARKER_SIZE_MM = 30.0
GAP_MM = 60.0
DEFAULT_ARUCO_DICT = "DICT_4X4_50"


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


def _load_camera_calibration(path: str | Path | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load camera matrix and distortion coefficients from .npz file."""
    if path is None:
        return None, None
    p = Path(path)
    if not p.is_file():
        return None, None
    try:
        data = np.load(str(p))
        K = data.get("cameraMatrix")
        dist = data.get("distCoeffs")
        if K is not None and dist is not None:
            return np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64)
    except Exception:
        pass
    return None, None


def _undistort_frame_bgr(frame: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Full-frame lens correction (same resolution as input). Used before ArUco on calibrated path."""
    return cv2.undistort(frame, K, dist)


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


def _pipeline_result_to_json(r: dict[str, Any]) -> dict[str, Any]:
    """Serialize a _compute_homographies_and_eval result into JSON-safe dict."""
    return {
        "homography_image_to_world_from_centers": None if r["h_i2w_c"] is None else r["h_i2w_c"].tolist(),
        "homography_world_to_image_from_centers": None if r["h_w2i_c"] is None else r["h_w2i_c"].tolist(),
        "homography_image_to_world_from_corners": None if r["h_i2w_k"] is None else r["h_i2w_k"].tolist(),
        "homography_world_to_image_from_corners": None if r["h_w2i_k"] is None else r["h_w2i_k"].tolist(),
        "image_points_px_tl_tr_br_bl": r["image_points_centers"].tolist(),
        "image_points_corners_px": r["image_points_corners"].reshape(-1, 2).tolist(),
        "evaluation": {
            "from_centers": r["ev_c"],
            "from_corners": r["ev_k"],
            "comparison": r["comparison"],
        },
    }


def _calibrate_from_frame(
    frame: np.ndarray,
    marker_size_mm: float,
    gap_mm: float,
    aruco_dict_name: str,
    expected_markers: int,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Raw pipeline: detectMarkers(frame) → homography.

    If camera_matrix + dist_coeffs are set, a second result is built as:
    undistort(frame) → detectMarkers(undistorted_frame) → homography.
    """
    corners, ids, _ = _detect_markers(frame, aruco_dict_name)
    markers_json = _markers_json_from_detection(corners, ids) if ids is not None else []
    has_calib = camera_matrix is not None and dist_coeffs is not None

    base_meta: dict[str, Any] = {
        "markers": markers_json,
        "marker_size_mm": float(marker_size_mm),
        "gap_mm": float(gap_mm),
        "first_frame_size": [int(frame.shape[1]), int(frame.shape[0])],
        "camera_calibration_used": has_calib,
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
            "undistorted": None,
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
            "undistorted": None,
            "detected_ids": [int(m["id"]) for m in marker_data],
            "ordered_ids_tl_tr_br_bl": [int(m["id"]) for m in ordered],
            "image_points_px_tl_tr_br_bl": raw["image_points_centers"].tolist(),
            "world_points_mm_tl_tr_br_bl": raw["world_points_centers"].tolist(),
            "image_points_corners_px": raw["image_points_corners"].reshape(-1, 2).tolist(),
            "world_points_corners_mm": raw["world_points_corners"].reshape(-1, 2).tolist(),
            **base_meta,
        }

    undist_block: dict[str, Any] | None = None
    if has_calib:
        # Calibrated path: undistort full frame → detect markers → homography (not undistortPoints on corners).
        frame_u = _undistort_frame_bgr(frame, camera_matrix, dist_coeffs)
        corners_u, ids_u, _ = _detect_markers(frame_u, aruco_dict_name)
        if ids_u is None or len(ids_u) < expected_markers:
            n_det = 0 if ids_u is None else int(len(ids_u.flatten()))
            undist_block = {
                "pipeline": "undistort_frame_then_detect_markers",
                "error": f"Detected {n_det} markers on undistorted frame, expected {expected_markers}.",
            }
        else:
            markers_json_u = _markers_json_from_detection(corners_u, ids_u)
            marker_data_u = _marker_centers(corners_u, ids_u)[:expected_markers]
            ordered_u = _order_markers_clockwise_from_top_left(marker_data_u)
            u = _compute_homographies_and_eval(ordered_u, marker_size_mm, gap_mm)
            if u["centers_ok"]:
                undist_block = {
                    **_pipeline_result_to_json(u),
                    "pipeline": "undistort_frame_then_detect_markers",
                    "markers": markers_json_u,
                }
            else:
                undist_block = {
                    "pipeline": "undistort_frame_then_detect_markers",
                    "error": "Failed to compute homography (centers) on undistorted frame.",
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
        "undistorted": undist_block,
        "detected_ids": [int(v) for v in ids.flatten().tolist()],
        "ordered_ids_tl_tr_br_bl": [int(m["id"]) for m in ordered],
        "image_points_px_tl_tr_br_bl": raw["image_points_centers"].tolist(),
        "world_points_mm_tl_tr_br_bl": raw["world_points_centers"].tolist(),
        "image_points_corners_px": raw["image_points_corners"].reshape(-1, 2).tolist(),
        "world_points_corners_mm": raw["world_points_corners"].reshape(-1, 2).tolist(),
        **base_meta,
    }


def calibrate_from_video_first_frame(
    video_path: str | Path,
    marker_size_mm: float = MARKER_SIZE_MM,
    gap_mm: float = GAP_MM,
    aruco_dict_name: str = DEFAULT_ARUCO_DICT,
    expected_markers: int = 4,
    output_homography_path: str | Path | None = None,
    camera_calibration_path: str | Path | None = None,
) -> Dict[str, Any]:
    """
    Detect ArUco markers on the first frame and compute homography.
    If camera_calibration_path is provided, also produces undistorted results.
    """
    K, dist = _load_camera_calibration(camera_calibration_path)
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
        camera_matrix=K,
        dist_coeffs=dist,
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
    marker_size_mm: float = MARKER_SIZE_MM,
    gap_mm: float = GAP_MM,
    aruco_dict_name: str = DEFAULT_ARUCO_DICT,
    expected_markers: int = 4,
    camera_calibration_path: str | Path | None = None,
) -> Dict[str, Any]:
    K, dist = _load_camera_calibration(camera_calibration_path)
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
        camera_matrix=K,
        dist_coeffs=dist,
    )


def _run_from_stdin_payload() -> bool:
    raw = sys.stdin.read().strip()
    if not raw:
        return False

    payload = json.loads(raw)
    mode = str(payload.get("mode", "")).strip().lower()
    marker_size_mm = float(payload.get("markerSizeMm", MARKER_SIZE_MM))
    gap_mm = float(payload.get("gapMm", GAP_MM))
    expected_markers = int(payload.get("expectedMarkers", 4))
    aruco_dict_name = str(payload.get("arucoDictName", DEFAULT_ARUCO_DICT))

    cam_calib_path: str | None = payload.get("cameraCalibrationPath")
    if cam_calib_path is None:
        auto = Path(__file__).resolve().parent / "camera_calibration.npz"
        if auto.is_file():
            cam_calib_path = str(auto)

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
            camera_calibration_path=cam_calib_path,
        )
    else:
        video_path = payload.get("videoPath")
        if not video_path:
            raise ValueError("videoPath is required when mode is not 'image'.")
        output_h_path = payload.get("outputHomographyPath")
        result = calibrate_from_video_first_frame(
            video_path=video_path,
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
            output_homography_path=output_h_path,
            camera_calibration_path=cam_calib_path,
        )

    print(json.dumps(result, ensure_ascii=True))
    return True


if __name__ == "__main__":
    try:
        if _run_from_stdin_payload():
            raise SystemExit(0)

        # Fallback manual run:
        # python aruco_calibration.py "path/to/video.mp4" "camera_calibration_h.npz"
        if len(sys.argv) < 2:
            print("Usage: python aruco_calibration.py <video_path> [output_homography_npz]")
            raise SystemExit(1)

        video_arg = sys.argv[1]
        output_arg = sys.argv[2] if len(sys.argv) > 2 else None
        result = calibrate_from_video_first_frame(
            video_arg,
            marker_size_mm=MARKER_SIZE_MM,
            gap_mm=GAP_MM,
            output_homography_path=output_arg,
        )
        print(json.dumps(result, ensure_ascii=True))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=True))
        raise SystemExit(1)
