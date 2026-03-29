#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Анализ точек (multi-metric):
- читает tuner_points_annotations.json в папке прогона
- проходит кадры из annotations.frames (опционально без «только фон» — см. includeBackgroundOnlyFrames в payload)
- внутри ROI считает наборы пикселей для:
  * ExG = 2*G-R-B
  * G - max(R,B)
  * G (raw)
  * local contrast по G
  * local contrast по ExG
  * вертикальный профиль яркости G (mean по y-строкам ROI)
- разделение по зонам:
  * laser_*: внутри полигона (если есть)
  * bg_*: ROI вне полигона (+5 px отступ от полигона)
- пишет Parquet в папку прогона (батчами, чтобы не держать все строки в RAM)

Сериализация: значения в списках метрик готовятся как float32 в to_py_list(), в Parquet для стабильности схемы
хранятся как list<float64> (расширение типа, смысл чисел тот же).

Payload (stdin JSON, опционально):
- writeBatchSize / parquetBatchSize: int >= 1, размер батча записи (по умолчанию 64)
- includeBackgroundOnlyFrames: bool, по умолчанию True. Если False — кадры без полигона лазера
  не экспортируются (меняет долю негативного класса в выборке).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

POLYGON_DILATE_PX = 5
LOCAL_CONTRAST_BLUR_K = 31
MAX_LASER_SAMPLES_PER_FRAME = 20_000
MAX_BG_SAMPLES_PER_FRAME = 30_000
PARQUET_WRITE_BATCH_SIZE = 64

# Порядок колонок совпадает с build_row(); используется для DataFrame и фиксированной Arrow-схемы.
POINTS_ANALYSIS_COLUMN_ORDER: tuple[str, ...] = (
    "run_id",
    "frame_id",
    "frame_key",
    "raw_frame_path",
    "has_laser",
    "roi_x0",
    "roi_y0",
    "roi_x1",
    "roi_y1",
    "roi_width",
    "roi_height",
    "roi_count",
    "laser_count_raw",
    "bg_count_raw",
    "laser_count_sampled",
    "bg_count_sampled",
    "laser_count",
    "bg_count",
    "laser_exg_values",
    "bg_exg_values",
    "laser_gmaxrb_values",
    "bg_gmaxrb_values",
    "laser_g_values",
    "bg_g_values",
    "laser_local_contrast_g_values",
    "bg_local_contrast_g_values",
    "laser_local_contrast_exg_values",
    "bg_local_contrast_exg_values",
    "laser_hue_values",
    "bg_hue_values",
    "laser_gnorm_values",
    "bg_gnorm_values",
    "laser_laba_values",
    "bg_laba_values",
    "laser_intensity_values",
    "bg_intensity_values",
    "laser_gradmag_values",
    "bg_gradmag_values",
    "roi_profile_g_mean_by_y",
    "component_aspect_ratio_max",
    "fwhm_vertical_profile_g_value",
)

_POINTS_STRING_COLS = frozenset({"run_id", "frame_key", "raw_frame_path"})
_POINTS_INT_COLS = frozenset(
    {
        "frame_id",
        "roi_x0",
        "roi_y0",
        "roi_x1",
        "roi_y1",
        "roi_width",
        "roi_height",
        "roi_count",
        "laser_count_raw",
        "bg_count_raw",
        "laser_count_sampled",
        "bg_count_sampled",
        "laser_count",
        "bg_count",
    }
)
_POINTS_NULLABLE_FLOAT_COLS = frozenset({"component_aspect_ratio_max", "fwhm_vertical_profile_g_value"})
_POINTS_LIST_FLOAT_COLS = frozenset(
    c
    for c in POINTS_ANALYSIS_COLUMN_ORDER
    if c.endswith("_values") or c == "roi_profile_g_mean_by_y"
)


def _field_for_points_analysis_column(name: str) -> pa.Field:
    if name in _POINTS_STRING_COLS:
        return pa.field(name, pa.large_string(), nullable=False)
    if name in _POINTS_INT_COLS:
        return pa.field(name, pa.int64(), nullable=False)
    if name == "has_laser":
        return pa.field(name, pa.bool_(), nullable=False)
    if name in _POINTS_NULLABLE_FLOAT_COLS:
        return pa.field(name, pa.float64(), nullable=True)
    if name in _POINTS_LIST_FLOAT_COLS:
        return pa.field(name, pa.list_(pa.float64()), nullable=False)
    raise ValueError(f"Неизвестная колонка points_analysis: {name!r}")


def points_analysis_parquet_schema() -> pa.Schema:
    """Фиксированная схема Parquet: list-колонки всегда list<float64> (входные значения из float32 в to_py_list — см. docstring модуля)."""
    return pa.schema([_field_for_points_analysis_column(n) for n in POINTS_ANALYSIS_COLUMN_ORDER])


def validate_points_analysis_dataframe_columns(df_columns: list[str]) -> None:
    got = set(df_columns)
    expected = set(POINTS_ANALYSIS_COLUMN_ORDER)
    if got != expected:
        missing = expected - got
        extra = got - expected
        raise RuntimeError(
            "Колонки DataFrame не совпадают с POINTS_ANALYSIS_COLUMN_ORDER "
            f"(проверьте build_row): missing={sorted(missing)} extra={sorted(extra)}"
        )


def write_empty_points_analysis_parquet(out_path: Path, schema: pa.Schema) -> None:
    """Один способ: пустая таблица с полной схемой, запись через pq.write_table."""
    arrays = {field.name: pa.array([], type=field.type) for field in schema}
    empty = pa.table(arrays, schema=schema)
    pq.write_table(empty, str(out_path), compression="snappy")


def read_payload() -> dict:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Файл не найден: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def compute_roi_rect(img_h: int, img_w: int, roi_meta: dict | None) -> tuple[int, int, int, int]:
    if not roi_meta:
        return 0, 0, img_w, img_h

    cw_frac = float(roi_meta.get("centerWidthFrac", 1.0))
    ys_frac = float(roi_meta.get("yStartFrac", 0.0))
    ye_frac = float(roi_meta.get("yEndFrac", 1.0))

    roi_w = int(round(img_w * cw_frac))
    x0 = (img_w - roi_w) // 2
    x1 = x0 + roi_w
    y0 = int(round(img_h * ys_frac))
    y1 = int(round(img_h * ye_frac))

    x0 = max(0, min(img_w, x0))
    x1 = max(x0, min(img_w, x1))
    y0 = max(0, min(img_h, y0))
    y1 = max(y0, min(img_h, y1))
    return x0, y0, x1, y1


def build_polygon_mask(img_h: int, img_w: int, points: list[list[float]]) -> np.ndarray:
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    pts = np.array(points, dtype=np.float32).reshape((-1, 1, 2))
    pts_int = np.round(pts).astype(np.int32)
    cv2.fillPoly(mask, [pts_int], 255)
    return mask


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, kernel, iterations=1)


def compute_exg(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return 2.0 * g - r - b


def compute_g_minus_max_rb(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return g - np.maximum(r, b)


def compute_local_contrast_map(metric_2d: np.ndarray, ksize: int = LOCAL_CONTRAST_BLUR_K) -> np.ndarray:
    k = int(max(3, ksize))
    if k % 2 == 0:
        k += 1
    mean_local = cv2.GaussianBlur(metric_2d, (k, k), 0)
    return metric_2d - mean_local


def compute_hue_map(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return hsv[:, :, 0].astype(np.float32)


def compute_g_norm_map(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return g / (r + g + b + 1.0)


def compute_lab_a_map(bgr: np.ndarray) -> np.ndarray:
    # OpenCV stores LAB in 8-bit by default: a* is shifted by +128.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[:, :, 1] - 128.0


def compute_intensity_map(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return r + g + b


def compute_gradient_magnitude_map(metric_2d: np.ndarray) -> np.ndarray:
    sx = cv2.Sobel(metric_2d, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(metric_2d, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(sx * sx + sy * sy)


def compute_component_aspect_ratio_max(mask_bool: np.ndarray) -> float | None:
    if mask_bool.size == 0:
        return None
    bin_mask = (mask_bool.astype(np.uint8) * 255)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if n <= 1:
        return None
    max_ratio = 0.0
    for label in range(1, n):
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if w <= 0 or h <= 0:
            continue
        max_ratio = max(max_ratio, float(w) / float(h))
    if max_ratio <= 0:
        return None
    return max_ratio


def compute_fwhm_vertical_profile(profile: np.ndarray) -> float | None:
    if profile.size == 0:
        return None
    prof = np.asarray(profile, dtype=np.float32).ravel()
    if prof.size == 0:
        return None
    vmax = float(np.max(prof))
    vmin = float(np.min(prof))
    if not np.isfinite(vmax) or not np.isfinite(vmin) or vmax <= vmin:
        return None
    half = vmin + 0.5 * (vmax - vmin)
    idx = np.flatnonzero(prof >= half)
    if idx.size == 0:
        return None
    return float(int(idx[-1]) - int(idx[0]) + 1)


def to_py_list(arr: np.ndarray) -> list[float]:
    if arr.size == 0:
        return []
    return arr.astype(np.float32).tolist()


def sample_indices(size: int, limit: int) -> np.ndarray:
    if size <= limit:
        return np.arange(size, dtype=np.int32)
    # Deterministic uniform sub-sampling preserves histogram shape while bounding memory.
    return np.linspace(0, size - 1, num=limit, dtype=np.int32)


def resolve_frame_path(raw_path: str, run_dir: Path) -> Path:
    p = Path(str(raw_path).strip())
    if p.is_absolute():
        return p
    return (run_dir / p).resolve()


def parse_write_batch_size(payload: dict) -> int:
    raw = payload.get("writeBatchSize")
    if raw is None:
        raw = payload.get("parquetBatchSize")
    if raw is None:
        return PARQUET_WRITE_BATCH_SIZE
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return PARQUET_WRITE_BATCH_SIZE
    return max(1, n)


def parse_include_background_only_frames(payload: dict) -> bool:
    """If True (default), export rows for frames without laser polygon (full ROI as bg). If False, skip those frames (changes negative-class statistics)."""
    v = payload.get("includeBackgroundOnlyFrames")
    if v is None:
        return True
    return bool(v)


def extract_frame_metric_sets(
    img_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    polygon_mask: np.ndarray | None,
) -> dict:
    x0, y0, x1, y1 = roi
    crop = img_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return {
            "laser_exg_values": [],
            "bg_exg_values": [],
            "laser_gmaxrb_values": [],
            "bg_gmaxrb_values": [],
            "laser_g_values": [],
            "bg_g_values": [],
            "laser_local_contrast_g_values": [],
            "bg_local_contrast_g_values": [],
            "laser_local_contrast_exg_values": [],
            "bg_local_contrast_exg_values": [],
            "laser_hue_values": [],
            "bg_hue_values": [],
            "laser_gnorm_values": [],
            "bg_gnorm_values": [],
            "laser_laba_values": [],
            "bg_laba_values": [],
            "laser_intensity_values": [],
            "bg_intensity_values": [],
            "laser_gradmag_values": [],
            "bg_gradmag_values": [],
            "roi_profile_g_mean_by_y": [],
            "component_aspect_ratio_max": None,
            "fwhm_vertical_profile_g_value": None,
            "laser_count_raw": 0,
            "bg_count_raw": 0,
            "laser_count_sampled": 0,
            "bg_count_sampled": 0,
            "laser_count": 0,
            "bg_count": 0,
            "roi_count": 0,
        }

    g_map = crop[:, :, 1].astype(np.float32)
    exg_map = compute_exg(crop)
    gmaxrb_map = compute_g_minus_max_rb(crop)
    lc_g_map = compute_local_contrast_map(g_map)
    lc_exg_map = compute_local_contrast_map(exg_map)
    hue_map = compute_hue_map(crop)
    gnorm_map = compute_g_norm_map(crop)
    laba_map = compute_lab_a_map(crop)
    intensity_map = compute_intensity_map(crop)
    gradmag_map = compute_gradient_magnitude_map(g_map)
    roi_profile_g = np.mean(g_map, axis=1)
    roi_count = int(g_map.size)
    fwhm_vertical_profile_g_value = compute_fwhm_vertical_profile(roi_profile_g)

    if polygon_mask is None:
        bg_exg = exg_map.reshape(-1)
        bg_gmaxrb = gmaxrb_map.reshape(-1)
        bg_g = g_map.reshape(-1)
        bg_lc_g = lc_g_map.reshape(-1)
        bg_lc_exg = lc_exg_map.reshape(-1)
        bg_hue = hue_map.reshape(-1)
        bg_gnorm = gnorm_map.reshape(-1)
        bg_laba = laba_map.reshape(-1)
        bg_intensity = intensity_map.reshape(-1)
        bg_gradmag = gradmag_map.reshape(-1)
        bg_count_raw = int(bg_g.size)
        bg_idx = sample_indices(int(bg_g.size), MAX_BG_SAMPLES_PER_FRAME)
        bg_exg = bg_exg[bg_idx]
        bg_gmaxrb = bg_gmaxrb[bg_idx]
        bg_g = bg_g[bg_idx]
        bg_lc_g = bg_lc_g[bg_idx]
        bg_lc_exg = bg_lc_exg[bg_idx]
        bg_hue = bg_hue[bg_idx]
        bg_gnorm = bg_gnorm[bg_idx]
        bg_laba = bg_laba[bg_idx]
        bg_intensity = bg_intensity[bg_idx]
        bg_gradmag = bg_gradmag[bg_idx]
        bg_count_sampled = int(bg_g.size)
        return {
            "laser_exg_values": [],
            "bg_exg_values": to_py_list(bg_exg),
            "laser_gmaxrb_values": [],
            "bg_gmaxrb_values": to_py_list(bg_gmaxrb),
            "laser_g_values": [],
            "bg_g_values": to_py_list(bg_g),
            "laser_local_contrast_g_values": [],
            "bg_local_contrast_g_values": to_py_list(bg_lc_g),
            "laser_local_contrast_exg_values": [],
            "bg_local_contrast_exg_values": to_py_list(bg_lc_exg),
            "laser_hue_values": [],
            "bg_hue_values": to_py_list(bg_hue),
            "laser_gnorm_values": [],
            "bg_gnorm_values": to_py_list(bg_gnorm),
            "laser_laba_values": [],
            "bg_laba_values": to_py_list(bg_laba),
            "laser_intensity_values": [],
            "bg_intensity_values": to_py_list(bg_intensity),
            "laser_gradmag_values": [],
            "bg_gradmag_values": to_py_list(bg_gradmag),
            "roi_profile_g_mean_by_y": to_py_list(roi_profile_g),
            "component_aspect_ratio_max": None,
            "fwhm_vertical_profile_g_value": fwhm_vertical_profile_g_value,
            "laser_count_raw": 0,
            "bg_count_raw": bg_count_raw,
            "laser_count_sampled": 0,
            "bg_count_sampled": bg_count_sampled,
            "laser_count": 0,
            "bg_count": bg_count_sampled,
            "roi_count": roi_count,
        }

    pmask_roi = polygon_mask[y0:y1, x0:x1]
    dilated_roi = dilate_mask(pmask_roi, POLYGON_DILATE_PX)

    laser_bool = pmask_roi > 0
    bg_bool = dilated_roi == 0

    laser_exg = exg_map[laser_bool]
    bg_exg = exg_map[bg_bool]
    laser_gmaxrb = gmaxrb_map[laser_bool]
    bg_gmaxrb = gmaxrb_map[bg_bool]
    laser_g = g_map[laser_bool]
    bg_g = g_map[bg_bool]
    laser_lc_g = lc_g_map[laser_bool]
    bg_lc_g = lc_g_map[bg_bool]
    laser_lc_exg = lc_exg_map[laser_bool]
    bg_lc_exg = lc_exg_map[bg_bool]
    laser_hue = hue_map[laser_bool]
    bg_hue = hue_map[bg_bool]
    laser_gnorm = gnorm_map[laser_bool]
    bg_gnorm = gnorm_map[bg_bool]
    laser_laba = laba_map[laser_bool]
    bg_laba = laba_map[bg_bool]
    laser_intensity = intensity_map[laser_bool]
    bg_intensity = intensity_map[bg_bool]
    laser_gradmag = gradmag_map[laser_bool]
    bg_gradmag = gradmag_map[bg_bool]
    laser_count_raw = int(laser_g.size)
    bg_count_raw = int(bg_g.size)
    component_aspect_ratio_max = compute_component_aspect_ratio_max(laser_bool)
    laser_idx = sample_indices(int(laser_g.size), MAX_LASER_SAMPLES_PER_FRAME)
    bg_idx = sample_indices(int(bg_g.size), MAX_BG_SAMPLES_PER_FRAME)
    laser_exg = laser_exg[laser_idx]
    bg_exg = bg_exg[bg_idx]
    laser_gmaxrb = laser_gmaxrb[laser_idx]
    bg_gmaxrb = bg_gmaxrb[bg_idx]
    laser_g = laser_g[laser_idx]
    bg_g = bg_g[bg_idx]
    laser_lc_g = laser_lc_g[laser_idx]
    bg_lc_g = bg_lc_g[bg_idx]
    laser_lc_exg = laser_lc_exg[laser_idx]
    bg_lc_exg = bg_lc_exg[bg_idx]
    laser_hue = laser_hue[laser_idx]
    bg_hue = bg_hue[bg_idx]
    laser_gnorm = laser_gnorm[laser_idx]
    bg_gnorm = bg_gnorm[bg_idx]
    laser_laba = laser_laba[laser_idx]
    bg_laba = bg_laba[bg_idx]
    laser_intensity = laser_intensity[laser_idx]
    bg_intensity = bg_intensity[bg_idx]
    laser_gradmag = laser_gradmag[laser_idx]
    bg_gradmag = bg_gradmag[bg_idx]
    laser_count_sampled = int(laser_g.size)
    bg_count_sampled = int(bg_g.size)
    return {
        "laser_exg_values": to_py_list(laser_exg),
        "bg_exg_values": to_py_list(bg_exg),
        "laser_gmaxrb_values": to_py_list(laser_gmaxrb),
        "bg_gmaxrb_values": to_py_list(bg_gmaxrb),
        "laser_g_values": to_py_list(laser_g),
        "bg_g_values": to_py_list(bg_g),
        "laser_local_contrast_g_values": to_py_list(laser_lc_g),
        "bg_local_contrast_g_values": to_py_list(bg_lc_g),
        "laser_local_contrast_exg_values": to_py_list(laser_lc_exg),
        "bg_local_contrast_exg_values": to_py_list(bg_lc_exg),
        "laser_hue_values": to_py_list(laser_hue),
        "bg_hue_values": to_py_list(bg_hue),
        "laser_gnorm_values": to_py_list(laser_gnorm),
        "bg_gnorm_values": to_py_list(bg_gnorm),
        "laser_laba_values": to_py_list(laser_laba),
        "bg_laba_values": to_py_list(bg_laba),
        "laser_intensity_values": to_py_list(laser_intensity),
        "bg_intensity_values": to_py_list(bg_intensity),
        "laser_gradmag_values": to_py_list(laser_gradmag),
        "bg_gradmag_values": to_py_list(bg_gradmag),
        "roi_profile_g_mean_by_y": to_py_list(roi_profile_g),
        "component_aspect_ratio_max": component_aspect_ratio_max,
        "fwhm_vertical_profile_g_value": fwhm_vertical_profile_g_value,
        "laser_count_raw": laser_count_raw,
        "bg_count_raw": bg_count_raw,
        "laser_count_sampled": laser_count_sampled,
        "bg_count_sampled": bg_count_sampled,
        "laser_count": laser_count_sampled,
        "bg_count": bg_count_sampled,
        "roi_count": roi_count,
    }


def build_row(
    run_id: str,
    frame_id: int,
    frame_key: str,
    raw_path: str,
    roi: tuple[int, int, int, int],
    has_laser: bool,
    metric_sets: dict,
) -> dict:
    x0, y0, x1, y1 = roi
    return {
        "run_id": run_id,
        "frame_id": frame_id,
        "frame_key": frame_key,
        "raw_frame_path": raw_path,
        "has_laser": has_laser,
        "roi_x0": int(x0),
        "roi_y0": int(y0),
        "roi_x1": int(x1),
        "roi_y1": int(y1),
        "roi_width": int(max(0, x1 - x0)),
        "roi_height": int(max(0, y1 - y0)),
        "roi_count": int(metric_sets.get("roi_count", 0)),
        "laser_count_raw": int(metric_sets.get("laser_count_raw", 0)),
        "bg_count_raw": int(metric_sets.get("bg_count_raw", 0)),
        "laser_count_sampled": int(metric_sets.get("laser_count_sampled", 0)),
        "bg_count_sampled": int(metric_sets.get("bg_count_sampled", 0)),
        "laser_count": int(metric_sets.get("laser_count", 0)),
        "bg_count": int(metric_sets.get("bg_count", 0)),
        "laser_exg_values": metric_sets.get("laser_exg_values", []),
        "bg_exg_values": metric_sets.get("bg_exg_values", []),
        "laser_gmaxrb_values": metric_sets.get("laser_gmaxrb_values", []),
        "bg_gmaxrb_values": metric_sets.get("bg_gmaxrb_values", []),
        "laser_g_values": metric_sets.get("laser_g_values", []),
        "bg_g_values": metric_sets.get("bg_g_values", []),
        "laser_local_contrast_g_values": metric_sets.get("laser_local_contrast_g_values", []),
        "bg_local_contrast_g_values": metric_sets.get("bg_local_contrast_g_values", []),
        "laser_local_contrast_exg_values": metric_sets.get("laser_local_contrast_exg_values", []),
        "bg_local_contrast_exg_values": metric_sets.get("bg_local_contrast_exg_values", []),
        "laser_hue_values": metric_sets.get("laser_hue_values", []),
        "bg_hue_values": metric_sets.get("bg_hue_values", []),
        "laser_gnorm_values": metric_sets.get("laser_gnorm_values", []),
        "bg_gnorm_values": metric_sets.get("bg_gnorm_values", []),
        "laser_laba_values": metric_sets.get("laser_laba_values", []),
        "bg_laba_values": metric_sets.get("bg_laba_values", []),
        "laser_intensity_values": metric_sets.get("laser_intensity_values", []),
        "bg_intensity_values": metric_sets.get("bg_intensity_values", []),
        "laser_gradmag_values": metric_sets.get("laser_gradmag_values", []),
        "bg_gradmag_values": metric_sets.get("bg_gradmag_values", []),
        "roi_profile_g_mean_by_y": metric_sets.get("roi_profile_g_mean_by_y", []),
        "component_aspect_ratio_max": metric_sets.get("component_aspect_ratio_max"),
        "fwhm_vertical_profile_g_value": metric_sets.get("fwhm_vertical_profile_g_value"),
    }


def main() -> int:
    try:
        payload = read_payload()
        run_dir_raw = payload.get("runDir") or payload.get("outDir")
        if not run_dir_raw or not str(run_dir_raw).strip():
            raise RuntimeError("Ожидался runDir (или outDir) в payload.")

        run_dir = Path(str(run_dir_raw).strip())
        run_id = str(payload.get("runId") or run_dir.name).strip()
        ann_name = str(payload.get("annotationsFileName") or "tuner_points_annotations.json").strip()
        output_name = str(payload.get("outputFileName") or "points_analysis.parquet").strip()

        ann_path = run_dir / ann_name
        out_path = run_dir / output_name

        annotations = load_json(ann_path)
        frames_list = annotations.get("frames", [])
        polygons_list = annotations.get("polygons", [])
        roi_meta = (annotations.get("meta") or {}).get("roi")

        poly_by_frame_id: dict[int, list] = {}
        for poly in polygons_list:
            fid = poly.get("frameId")
            if fid is not None and poly.get("isComplete"):
                pts = poly.get("points", [])
                if len(pts) >= 3:
                    poly_by_frame_id.setdefault(int(fid), []).append(pts)

        batch_size = parse_write_batch_size(payload)
        include_bg_only_frames = parse_include_background_only_frames(payload)

        errors: list[str] = []
        batch_rows: list[dict] = []
        rows_written = 0
        frames_with_laser_out = 0
        frames_background_out = 0

        try:
            import pandas as pd
        except Exception as exc:
            raise RuntimeError(
                "Для экспорта в Parquet нужен pandas + pyarrow. "
                "Установите: pip install pandas pyarrow"
            ) from exc

        parquet_schema = points_analysis_parquet_schema()
        writer: pq.ParquetWriter | None = None

        def flush_batch() -> None:
            nonlocal writer, batch_rows, rows_written
            if not batch_rows:
                return
            df = pd.DataFrame(batch_rows)
            validate_points_analysis_dataframe_columns(list(df.columns))
            df = df[list(POINTS_ANALYSIS_COLUMN_ORDER)]
            table = pa.Table.from_pandas(df, schema=parquet_schema, preserve_index=False)
            if writer is None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(str(out_path), parquet_schema, compression="snappy")
            writer.write_table(table)
            rows_written += len(batch_rows)
            batch_rows = []

        try:
            for frame_info in frames_list:
                fid = frame_info.get("id")
                if fid is None:
                    continue
                fid = int(fid)
                frame_key = frame_info.get("frameKey") or frame_info.get("label") or ""
                raw_path = str(frame_info.get("rawFramePath") or "")
                if not raw_path.strip():
                    errors.append(f"frame {fid}: пустой rawFramePath")
                    continue
                resolved_raw_path = resolve_frame_path(raw_path, run_dir)
                if not resolved_raw_path.is_file():
                    errors.append(
                        f"frame {fid}: файл не найден: raw='{raw_path}' resolved='{resolved_raw_path}'"
                    )
                    continue

                polygon_points_list = poly_by_frame_id.get(fid)
                has_laser = polygon_points_list is not None and len(polygon_points_list) > 0
                if not include_bg_only_frames and not has_laser:
                    continue

                img = cv2.imread(str(resolved_raw_path), cv2.IMREAD_COLOR)
                if img is None:
                    errors.append(
                        f"frame {fid}: не удалось прочитать: raw='{raw_path}' resolved='{resolved_raw_path}'"
                    )
                    continue

                h, w = img.shape[:2]
                roi = compute_roi_rect(h, w, roi_meta)

                if has_laser:
                    combined_mask = np.zeros((h, w), dtype=np.uint8)
                    for pts in polygon_points_list:
                        m = build_polygon_mask(h, w, pts)
                        combined_mask = cv2.bitwise_or(combined_mask, m)
                    metric_sets = extract_frame_metric_sets(img, roi, combined_mask)
                    del combined_mask
                else:
                    metric_sets = extract_frame_metric_sets(img, roi, None)

                row = build_row(
                    run_id=run_id,
                    frame_id=fid,
                    frame_key=frame_key,
                    raw_path=str(resolved_raw_path),
                    roi=roi,
                    has_laser=has_laser,
                    metric_sets=metric_sets,
                )
                del img
                del metric_sets

                if row.get("has_laser"):
                    frames_with_laser_out += 1
                else:
                    frames_background_out += 1

                batch_rows.append(row)
                if len(batch_rows) >= batch_size:
                    flush_batch()

            flush_batch()
        finally:
            if writer is not None:
                writer.close()

        if rows_written == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_empty_points_analysis_parquet(out_path, parquet_schema)

        result = {
            "ok": True,
            "runId": run_id,
            "annotationsPath": str(ann_path),
            "outputPath": str(out_path),
            "rowsCount": rows_written,
            "framesTotal": len(frames_list),
            "framesWithLaser": frames_with_laser_out,
            "framesBackground": frames_background_out,
        }
        if errors:
            result["warnings"] = errors[:20]

        sys.stdout.write(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
