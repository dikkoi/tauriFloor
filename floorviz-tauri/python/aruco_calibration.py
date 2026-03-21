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


def _calibrate_from_frame(
    frame: np.ndarray,
    marker_size_mm: float,
    gap_mm: float,
    aruco_dict_name: str,
    expected_markers: int,
) -> Dict[str, Any]:
    corners, ids, _ = _detect_markers(frame, aruco_dict_name)
    markers_json = _markers_json_from_detection(corners, ids) if ids is not None else []
    if ids is None or len(ids) < expected_markers:
        detected_ids = [] if ids is None else [int(v) for v in ids.flatten().tolist()]
        return {
            "ok": False,
            "message": f"Detected {len(detected_ids)} markers, expected {expected_markers}.",
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "detected_ids": detected_ids,
            "ordered_ids_tl_tr_br_bl": None,
            "image_points_px_tl_tr_br_bl": None,
            "world_points_mm_tl_tr_br_bl": None,
            "markers": markers_json,
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "first_frame_size": [int(frame.shape[1]), int(frame.shape[0])],
        }

    marker_data = _marker_centers(corners, ids)
    marker_data = marker_data[:expected_markers]
    ordered = _order_markers_clockwise_from_top_left(marker_data)

    image_points = np.array([m["center"] for m in ordered], dtype=np.float32)
    world_points = _build_world_points_mm(marker_size_mm, gap_mm)

    h_i2w, _ = cv2.findHomography(image_points, world_points, method=0)
    h_w2i, _ = cv2.findHomography(world_points, image_points, method=0)

    if h_i2w is None or h_w2i is None:
        return {
            "ok": False,
            "message": "Failed to compute homography.",
            "homography_image_to_world": None,
            "homography_world_to_image": None,
            "detected_ids": [int(m["id"]) for m in marker_data],
            "ordered_ids_tl_tr_br_bl": [int(m["id"]) for m in ordered],
            "image_points_px_tl_tr_br_bl": image_points.tolist(),
            "world_points_mm_tl_tr_br_bl": world_points.tolist(),
            "markers": markers_json,
            "marker_size_mm": float(marker_size_mm),
            "gap_mm": float(gap_mm),
            "first_frame_size": [int(frame.shape[1]), int(frame.shape[0])],
        }

    return {
        "ok": True,
        "message": "Homography computed successfully.",
        "homography_image_to_world": h_i2w.tolist(),
        "homography_world_to_image": h_w2i.tolist(),
        "detected_ids": [int(v) for v in ids.flatten().tolist()],
        "ordered_ids_tl_tr_br_bl": [int(m["id"]) for m in ordered],
        "image_points_px_tl_tr_br_bl": image_points.tolist(),
        "world_points_mm_tl_tr_br_bl": world_points.tolist(),
        "markers": markers_json,
        "marker_size_mm": float(marker_size_mm),
        "gap_mm": float(gap_mm),
        "first_frame_size": [int(frame.shape[1]), int(frame.shape[0])],
    }


def calibrate_from_video_first_frame(
    video_path: str | Path,
    marker_size_mm: float = MARKER_SIZE_MM,
    gap_mm: float = GAP_MM,
    aruco_dict_name: str = DEFAULT_ARUCO_DICT,
    expected_markers: int = 4,
    output_homography_path: str | Path | None = None,
) -> Dict[str, Any]:
    """
    Detect ArUco markers on the first frame and compute homography.

    Returns:
      - ok: bool
      - message: str
      - homography_image_to_world: 3x3 list or None
      - homography_world_to_image: 3x3 list or None
      - detected_ids: list[int]
      - ordered_ids_tl_tr_br_bl: list[int] or None
      - image_points_px_tl_tr_br_bl: list[[x, y]] or None
      - world_points_mm_tl_tr_br_bl: list[[x, y]] or None
      - first_frame_size: [width, height] or None
    """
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
        np.savez(
            str(out_path),
            homography_image_to_world=h_i2w,
            homography_world_to_image=h_w2i,
            marker_size_mm=float(marker_size_mm),
            gap_mm=float(gap_mm),
            ordered_ids=ordered_ids,
            image_points_px=image_points,
            world_points_mm=world_points,
        )

    if result["ok"]:
        result["message"] = "Homography computed successfully from first frame."
    return result


def calibrate_from_image_path(
    image_path: str | Path,
    marker_size_mm: float = MARKER_SIZE_MM,
    gap_mm: float = GAP_MM,
    aruco_dict_name: str = DEFAULT_ARUCO_DICT,
    expected_markers: int = 4,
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
