#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import json
import re
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
try:
    from PIL import Image, ImageOps
except Exception:
    Image = None
    ImageOps = None

from aruco_calibration import find_homography_for_video_analysis

# =========================
# ЛОГ ПРОГОНА (cwd = папка openCV/.runs/cv/cv_<id>/)
# =========================
_pipeline_log_fp = None
_pipeline_jsonl_fp = None


class TimingStats:
    """Накопление wall-clock (perf_counter) по именованным блокам."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    def add(self, name: str, dt: float) -> None:
        self.sums[name] += float(dt)
        self.counts[name] += 1

    def merge(self, other: "TimingStats") -> None:
        for k, v in other.sums.items():
            self.sums[k] += v
        for k, v in other.counts.items():
            self.counts[k] += v

    def total(self) -> float:
        return float(sum(self.sums.values()))

    def as_json_dict(self) -> dict:
        out = {}
        for name in sorted(self.sums.keys()):
            s = self.sums[name]
            c = self.counts.get(name, 0)
            out[name] = {
                "seconds": round(s, 6),
                "calls": int(c),
                "avg_ms": round((s / c * 1000.0) if c else 0.0, 4),
            }
        out["_total_seconds"] = round(self.total(), 6)
        return out


@contextmanager
def time_scope(stats: Optional[TimingStats], name: str):
    if stats is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        stats.add(name, time.perf_counter() - t0)


def log_timing_summary(stats: TimingStats, title: str, *, video_file: Optional[str] = None) -> None:
    """Текст в cv_pipeline_log.txt + JSON-событие в cv_pipeline_events.jsonl."""
    if not stats.sums:
        pipeline_log(f"[timing] {title}: (пусто)")
        return
    total = stats.total()
    lines = [f"[timing] {title} — всего {total:.3f}s"]
    items = sorted(stats.sums.items(), key=lambda x: -x[1])
    for name, s in items:
        c = stats.counts.get(name, 0)
        pct = (100.0 * s / total) if total > 0 else 0.0
        avg_ms = (s / c * 1000.0) if c else 0.0
        lines.append(
            f"  {name}: {s:.3f}s  ({pct:.1f}%)  calls={c}  avg={avg_ms:.2f}ms"
        )
    for line in lines:
        pipeline_log(line)
    ev = {"stage": "timing_summary", "title": title, "seconds_total": round(total, 6), "breakdown": stats.as_json_dict()}
    if video_file is not None:
        ev["file"] = video_file
    pipeline_event(ev)


def write_timing_file(path: Path, stats: TimingStats, title: str) -> None:
    """Текстовая таблица с заголовками и пояснением префиксов имён блоков."""
    total = stats.total()
    lines = [
        "# cv_pipeline_timing.txt — разбивка времени по блокам (time.perf_counter, накоплено по вызовам)",
        "#",
        "# Префиксы имён блоков:",
        "#   af.*   — внутри analyze_frame (маска, компоненты, ridge, линия)",
        "#   pv.*   — обработка видео: открытие, гомография, чтение кадров, копии кадров, CSV",
        "#   evt.*  — финализация события лазера (метрики, сохранение debug PNG, манифест)",
        "#   main.* — загрузка height_model и запись JSON в конце прогона",
        "#",
        "# Проценты считаются от суммы секунд по всем строкам ниже (не от полного wall-clock процесса).",
        "#",
        f"# Заголовок прогона: {title}",
        f"# Сумма по учтённым блокам (сек): {total:.6f}",
        "#",
        "block_name\tseconds\tcalls\tpercent_of_table_sum\tavg_ms_per_call",
    ]
    items = sorted(stats.sums.items(), key=lambda x: -x[1])
    for name, s in items:
        c = stats.counts.get(name, 0)
        pct = (100.0 * s / total) if total > 0 else 0.0
        avg_ms = (s / c * 1000.0) if c else 0.0
        lines.append(f"{name}\t{s:.6f}\t{c}\t{pct:.2f}\t{avg_ms:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pipeline_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def pipeline_log(msg: str) -> None:
    """Текстовый лог: cv_pipeline_log.txt в каталоге текущего прогона."""
    global _pipeline_log_fp
    if _pipeline_log_fp is None:
        return
    _pipeline_log_fp.write(f"{_pipeline_ts()} | {msg}\n")
    _pipeline_log_fp.flush()


def pipeline_event(obj: dict) -> None:
    """
    События в формате JSON Lines (расширение .jsonl — не опечатка):
    каждая строка файла — один валидный JSON-объект (удобно дописывать и парсить построчно).
    Синоним: NDJSON. Файл: cv_pipeline_events.jsonl
    """
    global _pipeline_jsonl_fp
    if _pipeline_jsonl_fp is None:
        return
    row = {"ts": _pipeline_ts(), **obj}
    _pipeline_jsonl_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    _pipeline_jsonl_fp.flush()


def open_pipeline_logging() -> None:
    global _pipeline_log_fp, _pipeline_jsonl_fp
    cwd = Path.cwd()
    _pipeline_log_fp = open(cwd / "cv_pipeline_log.txt", "w", encoding="utf-8")
    _pipeline_jsonl_fp = open(cwd / "cv_pipeline_events.jsonl", "w", encoding="utf-8")
    pipeline_log(f"=== старт cv_analyze_selected, cwd={cwd} ===")


def close_pipeline_logging() -> None:
    global _pipeline_log_fp, _pipeline_jsonl_fp
    if _pipeline_log_fp is not None:
        try:
            pipeline_log("=== конец cv_analyze_selected ===")
        finally:
            _pipeline_log_fp.close()
            _pipeline_log_fp = None
    if _pipeline_jsonl_fp is not None:
        _pipeline_jsonl_fp.close()
        _pipeline_jsonl_fp = None


# =========================
# ВХОД / ВЫХОД
# =========================
VIDEO_DIR = "videos"
OUTPUT_CSV = "laser_technical_fixed.csv"
DEBUG_DIR = Path("debug_frames_fixed")
DEBUG_FRAMES_DIR = DEBUG_DIR / "frames"
DEBUG_MASKS_DIR = DEBUG_DIR / "masks"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# =========================
# ПАРАМЕТРЫ ДЕТЕКТА
# =========================
FRAME_STRIDE = 1
CENTER_ROI_FRAC = 0.40
IGNORE_TOP_PX = 150

MIN_G = 60
EXG_THRESHOLD = 60
MIN_MASK_PIXELS = 120
MIN_POINTS_FOR_FIT = 12
MIN_COMPONENT_AREA = 20

# =========================
# ЛОГИКА СОБЫТИЯ / ПЛАТО
# =========================
MAX_GAP_FRAMES = 1
MIN_EVENT_FRAMES = 2
MIN_GOOD_FRAMES = 3

PLATEAU_MIN_Y = 200.0
PLATEAU_MAX_Y = 470.0
PLATEAU_MIN_MASK_PIXELS = 150
PLATEAU_MAX_BAND_PX = 35.0
PLATEAU_MAX_RESID_STD = 3.5
PLATEAU_MIN_INLIER_FRACTION = 0.60
PLATEAU_MIN_X_SPAN = 90.0
PLATEAU_MAX_COMPONENT_HEIGHT = 80
Y_CONSENSUS_SPAN = 3.5

# Калибровка ArUco / гомография при анализе видео
DEFAULT_MARKER_SIZE_MM = 30.0
DEFAULT_GAP_MM = 60.0
DEFAULT_ARUCO_DICT_NAME = "DICT_4X4_50"
DEFAULT_EXPECTED_MARKERS = 4
DEFAULT_INITIAL_CALIBRATION_FRAMES = 20
DEFAULT_MAX_MEAN_ABS_ERROR_CENTER_DISTANCE_MM = 0.01


def read_stdin_payload():
    """JSON из stdin (запуск из Tauri); при отсутствии — пустой dict."""
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            return {}
        return json.loads(raw)
    except Exception:
        return {}


def image_point_xy_to_world_mm(x: float, y: float, h_i2w: np.ndarray):
    """Пиксели (полный кадр) → мм в мировой плоскости маркеров."""
    if h_i2w is None or not np.isfinite(x) or not np.isfinite(y):
        return None, None
    pts = np.array([[[float(x), float(y)]]], dtype=np.float32)
    w = cv2.perspectiveTransform(pts, np.asarray(h_i2w, dtype=np.float64))
    return float(w[0, 0, 0]), float(w[0, 0, 1])


def load_floor_height_coeffs(marker_size_mm: float, gap_mm: float):
    """
    Коэффициенты h = a*x + b*y + c (мм над полом) по опорным точкам из height_model.
    При ошибке импорта/подгонки — None.
    """
    try:
        from height_model import default_reference_points_mm, fit_height_plane_robust

        pts = default_reference_points_mm(marker_size_mm, gap_mm)
        coeffs, _diag = fit_height_plane_robust(pts)
        return coeffs
    except Exception:
        return None


def real_floor_height_mm(floor_coeffs, x_px, y_px, h_i2w):
    """
    Высота над полом (мм) в выбранной точке кадра.

    Важно про системы координат:
    - Пиксель (x_px, y_px) сначала переводится гомографией H в (x_mm, y_mm) — это **координаты
      в плоскости печати маркеров** (та же ось, что в aruco_calibration: x вправо, y «вниз»
      по развёртке мишени), **не** «расстояние от верха кадра» и **не** вертикальная высота.
    - Модель height_model: h_пол = a*x_mm + b*y_mm + c — **вертикальное** расстояние от пола
      до точки **на плоскости мишени** в этих (x_mm, y_mm), откалиброванное по измеренным углам.

    Ограничение: если лазер рисуется **не в плоскости маркеров** (например, только на полу перед
    мишенью), одна гомография даёт пересечение луча с **плоскостью мишени**, а не истинную
    точку на полу — тогда (x_mm, y_mm) и h_пол могут не соответствовать реальности.
    """
    if floor_coeffs is None or h_i2w is None:
        return None
    if x_px is None or y_px is None:
        return None
    if not np.isfinite(float(x_px)) or not np.isfinite(float(y_px)):
        return None
    x_mm, y_mm = image_point_xy_to_world_mm(float(x_px), float(y_px), h_i2w)
    if x_mm is None or y_mm is None:
        return None
    return float(floor_coeffs.predict(x_mm, y_mm))


def sanitize_homography_report(cal: dict) -> dict:
    """Убираем тяжёлый calibration_result из отчёта (при необходимости остаётся сводка)."""
    out = {k: v for k, v in cal.items() if k != "calibration_result"}
    return out


def load_image_frame_with_orientation(path: Path):
    if Image is not None and ImageOps is not None:
        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                arr = np.array(img, dtype=np.uint8)
            frame_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return frame_bgr
        except Exception:
            pass

    return cv2.imread(str(path))

# =========================
# ПРАВИЛА СТАТУСА
# =========================
STATUS_MIN_MASK_MEAN = 150
STATUS_MAX_BAND_MEAN = 40
STATUS_MAX_Y_STD = 1.25
STATUS_MAX_RESID_STD = 3.5
STATUS_MIN_INLIER_FRACTION = 0.60
STATUS_MIN_X_SPAN = 50


# -----------------------------------------------------------------------------
# БАЗОВЫЕ УТИЛИТЫ
# -----------------------------------------------------------------------------

def safe_mean(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.mean(arr))


def safe_median(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.median(arr))


def safe_std(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.std(arr))


def extract_numeric_part(name: str) -> str:
    nums = re.findall(r"\d+", name)
    return nums[-1] if nums else "000"


def finite_or_none(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def round_for_csv(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return round(float(value), 2)
    return value


def clip_finite(value, default=0.0):
    return float(value) if np.isfinite(value) else float(default)


# -----------------------------------------------------------------------------
# МАСКА / КАНАЛЫ
# -----------------------------------------------------------------------------

def build_mask_and_channels(roi_bgr):
    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)

    exg = 2 * g - r - b
    intensity = r + g + b

    cond_exg = (g >= MIN_G) & (exg >= EXG_THRESHOLD)
    cond_core = (intensity >= 600) & (g >= 230) & (g >= r) & (g >= b)

    mask = (cond_exg | cond_core).astype(np.uint8) * 255
    mask = cv2.medianBlur(mask, 5)

    if IGNORE_TOP_PX > 0:
        cut = min(IGNORE_TOP_PX, mask.shape[0])
        mask[:cut, :] = 0

    return mask, r, g, b, exg, intensity


def bbox_from_mask(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def weighted_y_from_mask(mask, weight_map=None):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return np.nan

    if weight_map is None:
        return float(np.median(ys))

    w = weight_map[ys, xs].astype(np.float32)
    np.maximum(w, 0, out=w)
    s = float(w.sum())
    if s <= 0:
        return float(np.median(ys))
    return float((ys.astype(np.float32) * w).sum() / s)


def fit_line_slope(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) < 10:
        return np.nan

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)]).reshape(-1, 1, 2)
    line = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    vx = float(line[0])
    vy = float(line[1])

    if abs(vx) < 1e-6:
        return np.inf
    return vy / vx


# -----------------------------------------------------------------------------
# ГЕОМЕТРИЯ ЛИНИИ
# -----------------------------------------------------------------------------

def get_signal_map(mode, exg, g, intensity):
    if mode == "exg":
        return exg
    if mode == "g":
        return g
    if mode == "intensity":
        return intensity
    raise ValueError(f"Unknown mode: {mode}")


def extract_column_ridge(mask, signal_map):
    h, w = mask.shape
    xs_out = []
    ys_out = []
    scores_out = []

    for x in range(w):
        col_idx = np.where(mask[:, x] > 0)[0]
        if len(col_idx) == 0:
            continue

        vals = signal_map[col_idx, x]
        j = int(np.argmax(vals))

        y = int(col_idx[j])
        peak = float(vals[j])

        if 1 <= y < h - 1:
            v1 = float(signal_map[y - 1, x])
            v2 = float(signal_map[y, x])
            v3 = float(signal_map[y + 1, x])
            denom = (v1 - 2 * v2 + v3)
            if abs(denom) > 1e-6:
                dy = 0.5 * (v1 - v3) / denom
                y = y + dy

        xs_out.append(float(x))
        ys_out.append(float(y))
        scores_out.append(peak)

    if not xs_out:
        return (
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
        )

    return (
        np.asarray(xs_out, dtype=np.float32),
        np.asarray(ys_out, dtype=np.float32),
        np.asarray(scores_out, dtype=np.float32),
    )


def fit_line_simple(xs, ys):
    if len(xs) < 2:
        return np.nan, np.nan
    k, b = np.polyfit(xs, ys, 1)
    return float(k), float(b)


def robust_line_from_points(xs, ys, scores=None):
    empty = {
        "status": "NO_POINTS",
        "n_raw": len(xs),
        "n_stage1": 0,
        "n_final": 0,
        "k": np.nan,
        "b": np.nan,
        "resid_std": np.nan,
        "inlier_fraction": np.nan,
        "x_span_final": np.nan,
    }
    if len(xs) == 0:
        return empty

    med_y = np.median(ys)
    mad_y = np.median(np.abs(ys - med_y))
    thr_y = max(8.0, 3.0 * float(mad_y))

    keep1 = np.abs(ys - med_y) <= thr_y
    xs1 = xs[keep1]
    ys1 = ys[keep1]
    empty["n_stage1"] = int(len(xs1))

    if len(xs1) < MIN_POINTS_FOR_FIT:
        empty["status"] = "TOO_FEW_STAGE1"
        return empty

    k_pre, b_pre = fit_line_simple(xs1, ys1)
    resid = ys1 - (k_pre * xs1 + b_pre)
    mad_r = np.median(np.abs(resid - np.median(resid)))
    thr_r = max(4.0, 3.0 * float(mad_r))

    keep2 = np.abs(resid) <= thr_r
    xs2 = xs1[keep2]
    ys2 = ys1[keep2]
    empty["n_final"] = int(len(xs2))
    empty["inlier_fraction"] = float(len(xs2) / max(1, len(xs)))

    if len(xs2) < MIN_POINTS_FOR_FIT:
        empty["status"] = "TOO_FEW_FINAL"
        return empty

    k, b = fit_line_simple(xs2, ys2)
    resid2 = ys2 - (k * xs2 + b)

    return {
        "status": "OK",
        "n_raw": len(xs),
        "n_stage1": int(len(xs1)),
        "n_final": int(len(xs2)),
        "k": float(k),
        "b": float(b),
        "resid_std": safe_std(resid2.tolist()),
        "inlier_fraction": float(len(xs2) / max(1, len(xs))),
        "x_span_final": float(xs2.max() - xs2.min()) if len(xs2) else np.nan,
    }


# -----------------------------------------------------------------------------
# ВЫБОР КОМПОНЕНТЫ / КАЧЕСТВО КАДРА
# -----------------------------------------------------------------------------

def component_score(comp, roi_w):
    cx = float(comp["cx"])
    dist_to_center = abs(cx - 0.5 * roi_w) / max(1.0, 0.5 * roi_w)
    width_score = min(comp["w"], roi_w)
    area_score = np.sqrt(max(1.0, comp["area"]))
    aspect = comp["w"] / max(1.0, comp["h"])
    height_penalty = max(0.0, comp["h"] - PLATEAU_MAX_COMPONENT_HEIGHT)
    expected_y = 0.5 * (PLATEAU_MIN_Y + PLATEAU_MAX_Y)
    y_penalty = abs(float(comp["cy"]) - expected_y)
    return float(
        2.0 * width_score
        + 5.0 * area_score
        + 25.0 * min(aspect, 20.0)
        - 40.0 * dist_to_center
        - 2.0 * height_penalty
        - 5.0 * y_penalty
    )


def frame_is_plateau_candidate(analysis):
    y = analysis["y_weighted_exg"]
    geom = analysis["geom"]
    comp = analysis.get("laser_component")

    if not analysis["laser_detected"]:
        return False
    if not np.isfinite(y):
        return False
    if not (PLATEAU_MIN_Y < y < PLATEAU_MAX_Y):
        return False
    if analysis["mask_pixels"] < PLATEAU_MIN_MASK_PIXELS:
        return False
    if np.isfinite(analysis["band_px"]) and analysis["band_px"] > PLATEAU_MAX_BAND_PX:
        return False
    if comp is not None and comp["h"] > PLATEAU_MAX_COMPONENT_HEIGHT:
        return False
    if geom["status"] != "OK":
        return False
    if np.isfinite(geom["resid_std"]) and geom["resid_std"] > PLATEAU_MAX_RESID_STD:
        return False
    if np.isfinite(geom["inlier_fraction"]) and geom["inlier_fraction"] < PLATEAU_MIN_INLIER_FRACTION:
        return False
    if np.isfinite(geom["x_span_final"]) and geom["x_span_final"] < PLATEAU_MIN_X_SPAN:
        return False
    return True


def choose_representative_frame(frames):
    if not frames:
        return None

    ys = [f["analysis"]["y_weighted_exg"] for f in frames if np.isfinite(f["analysis"]["y_weighted_exg"])]
    y_med = safe_median(ys)
    if not np.isfinite(y_med):
        return max(frames, key=frame_quality_score)

    best = None
    best_score = -1e18
    for item in frames:
        a = item["analysis"]
        y = a["y_weighted_exg"]
        y_dev = abs(y - y_med) if np.isfinite(y) else 99.0
        score = -1000.0 * y_dev + frame_quality_score(item)
        if score > best_score:
            best_score = score
            best = item
    return best


def frame_quality_score(item):
    a = item["analysis"]
    geom = a["geom"]
    return float(
        a["mask_pixels"]
        - clip_finite(a.get("band_px"), 100.0)
        - clip_finite(geom.get("resid_std"), 10.0)
        + clip_finite(geom.get("inlier_fraction"), 0.0)
    )


def find_consensus_group(good_frames):
    if len(good_frames) < MIN_GOOD_FRAMES:
        return []

    ordered = sorted(
        [(i, f["analysis"]["y_weighted_exg"]) for i, f in enumerate(good_frames)],
        key=lambda t: t[1],
    )
    ys = [t[1] for t in ordered]
    best_l = 0
    best_r = -1
    best_size = 0
    best_score_sum = -1e18
    l = 0

    for r in range(len(ys)):
        while ys[r] - ys[l] > Y_CONSENSUS_SPAN:
            l += 1
        idxs = [ordered[k][0] for k in range(l, r + 1)]
        size = len(idxs)
        score_sum = sum(frame_quality_score(good_frames[idx]) for idx in idxs)
        if size > best_size or (size == best_size and score_sum > best_score_sum):
            best_l = l
            best_r = r
            best_size = size
            best_score_sum = score_sum

    if best_r < best_l:
        return []

    span = ys[best_r] - ys[best_l]
    size = best_r - best_l + 1
    if size < MIN_GOOD_FRAMES or span > Y_CONSENSUS_SPAN:
        return []

    idx_set = {ordered[k][0] for k in range(best_l, best_r + 1)}
    return [good_frames[i] for i in range(len(good_frames)) if i in idx_set]


def select_measurement_frames(event_frames):
    if not event_frames:
        return [], [], "NO_EVENT"

    good_frames = [f for f in event_frames if frame_is_plateau_candidate(f["analysis"])]
    if len(good_frames) < MIN_GOOD_FRAMES:
        return good_frames, [], "TOO_FEW_GOOD_FRAMES"

    consensus_group = find_consensus_group(good_frames)
    if len(consensus_group) < MIN_GOOD_FRAMES:
        if len(good_frames) >= MIN_GOOD_FRAMES:
            return good_frames, good_frames, "FALLBACK_GOOD_FRAMES"
        return good_frames, [], "NO_CONSENSUS_GROUP"

    return good_frames, consensus_group, "OK"


# -----------------------------------------------------------------------------
# АНАЛИЗ КАДРА
# -----------------------------------------------------------------------------

def analyze_frame(frame_bgr, timing: Optional[TimingStats] = None):
    h, w = frame_bgr.shape[:2]
    roi_w = max(1, int(w * CENTER_ROI_FRAC))
    x0 = (w - roi_w) // 2
    x1 = x0 + roi_w

    roi = frame_bgr[:, x0:x1]
    with time_scope(timing, "af.mask_channels"):
        mask, r, g, b, exg, intensity = build_mask_and_channels(roi)

    with time_scope(timing, "af.connected_components"):
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    with time_scope(timing, "af.components_pick"):
        components = []
        for i in range(1, num_labels):
            comp_area = int(stats[i, cv2.CC_STAT_AREA])
            if comp_area < MIN_COMPONENT_AREA:
                continue

            comp_x = int(stats[i, cv2.CC_STAT_LEFT])
            comp_y = int(stats[i, cv2.CC_STAT_TOP])
            comp_w = int(stats[i, cv2.CC_STAT_WIDTH])
            comp_h = int(stats[i, cv2.CC_STAT_HEIGHT])
            cx, cy = centroids[i]

            components.append({
                "id": i,
                "x": comp_x,
                "y": comp_y,
                "w": comp_w,
                "h": comp_h,
                "area": comp_area,
                "cx": float(cx),
                "cy": float(cy),
                "score": 0.0,
            })

        components = [c for c in components if PLATEAU_MIN_Y < c["cy"] < PLATEAU_MAX_Y]

        for comp in components:
            comp["score"] = component_score(comp, roi_w)

        laser_component = max(components, key=lambda c: c["score"]) if components else None

        selected_mask = np.zeros_like(mask)
        if laser_component is not None:
            selected_mask[labels == laser_component["id"]] = 255

    ys, xs = np.where(selected_mask > 0)
    mask_pixels = int(len(xs))
    laser_detected = mask_pixels >= MIN_MASK_PIXELS

    y_weighted_exg = np.nan
    y_mask_median = np.nan
    band_px = np.nan
    slope_dy_dx = np.nan
    bbox = (np.nan, np.nan, np.nan, np.nan)

    with time_scope(timing, "af.mask_metrics"):
        if mask_pixels > 0:
            y_weighted_exg = weighted_y_from_mask(selected_mask, exg)
            y_mask_median = float(np.median(ys)) if len(ys) else np.nan
            bbox = bbox_from_mask(selected_mask)
            band_px = float(np.percentile(ys, 90) - np.percentile(ys, 10))
            slope_dy_dx = fit_line_slope(selected_mask)

    signal_map = get_signal_map("intensity", exg, g, intensity)
    with time_scope(timing, "af.ridge_columns"):
        ridge_xs, ridge_ys, ridge_scores = extract_column_ridge(selected_mask, signal_map)
    with time_scope(timing, "af.robust_line"):
        geom = robust_line_from_points(ridge_xs, ridge_ys, ridge_scores)
    y_ridge_mean = float(np.mean(ridge_ys)) if len(ridge_ys) else np.nan
    # Гауссовый сабпиксель отключён (был основным узким местом по времени).
    y_gauss_subpixel = np.nan

    return {
        "frame_h": h,
        "frame_w": w,
        "roi_x0": x0,
        "roi_x1": x1,
        "roi_w": roi_w,
        "roi": roi,
        "mask": selected_mask,
        "full_mask": mask,
        "components": components,
        "laser_component": laser_component,
        "laser_detected": bool(laser_detected),
        "mask_pixels": mask_pixels,
        "y_weighted_exg": y_weighted_exg,
        "y_mask_median": y_mask_median,
        "y_ridge_mean": y_ridge_mean,
        "y_gauss_subpixel": y_gauss_subpixel,
        "band_px": band_px,
        "slope_dy_dx": slope_dy_dx,
        "bbox": bbox,
        "ridge_xs": ridge_xs,
        "ridge_ys": ridge_ys,
        "geom": geom,
        "plateau_candidate": frame_is_plateau_candidate({
            "laser_detected": bool(laser_detected),
            "y_weighted_exg": y_weighted_exg,
            "mask_pixels": mask_pixels,
            "band_px": band_px,
            "laser_component": laser_component,
            "geom": geom,
        }),
    }


def draw_debug_overlay(frame_bgr, analysis, event_label, status_short, measure_window=None):
    frame = frame_bgr.copy()
    x0 = int(analysis["roi_x0"])
    x1 = int(analysis["roi_x1"])
    roi = frame[:, x0:x1]

    full_mask = analysis.get("full_mask", analysis["mask"])
    components = analysis.get("components", [])
    laser_component = analysis.get("laser_component")

    cv2.rectangle(frame, (x0, 0), (x1, frame.shape[0] - 1), (255, 0, 0), 2)

    contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi, contours, -1, (0, 255, 0), 2)

    for comp in components:
        comp_x = comp["x"]
        comp_y = comp["y"]
        comp_w = comp["w"]
        comp_h = comp["h"]

        if laser_component is not None and comp["id"] == laser_component["id"]:
            color = (0, 0, 255)
        else:
            color = (255, 255, 0)

        cv2.rectangle(roi, (comp_x, comp_y), (comp_x + comp_w, comp_y + comp_h), color, 2)
        cv2.circle(roi, (int(comp["cx"]), int(comp["cy"])), 4, color, -1)

    bx0, by0, bx1, by1 = analysis["bbox"]
    if np.isfinite(bx0):
        cv2.rectangle(roi, (int(bx0), int(by0)), (int(bx1), int(by1)), (0, 255, 255), 2)

    geom = analysis["geom"]
    if geom["status"] == "OK" and np.isfinite(geom["k"]) and np.isfinite(geom["b"]):
        k = geom["k"]
        b = geom["b"]
        y_left = int(round(k * 0 + b))
        y_right = int(round(k * (roi.shape[1] - 1) + b))
        cv2.line(roi, (0, y_left), (roi.shape[1] - 1, y_right), (0, 0, 255), 2)

    y_meas = analysis["y_weighted_exg"]
    if np.isfinite(y_meas):
        cx = roi.shape[1] // 2
        cy = int(round(y_meas))
        cv2.circle(roi, (cx, cy), 6, (255, 0, 255), -1)

    y_ridge_mean = analysis.get("y_ridge_mean", np.nan)
    if np.isfinite(y_ridge_mean):
        cx = roi.shape[1] // 2
        cy = int(round(y_ridge_mean))
        cv2.circle(roi, (cx, cy), 6, (255, 255, 0), -1)

    y_mask_median = analysis.get("y_mask_median", np.nan)
    if np.isfinite(y_mask_median):
        cx = roi.shape[1] // 2
        cy = int(round(y_mask_median))
        cv2.circle(roi, (cx, cy), 6, (0, 255, 255), -1)

    lines = [
        f"event={event_label}",
        f"status={status_short}",
        f"components={len(components)}",
        f"mask={analysis['mask_pixels']}",
        f"plateau={'yes' if analysis.get('plateau_candidate') else 'no'}",
        f"y={analysis['y_weighted_exg']:.2f}" if np.isfinite(analysis["y_weighted_exg"]) else "y=nan",
        f"band={analysis['band_px']:.1f}" if np.isfinite(analysis["band_px"]) else "band=nan",
        f"resid={geom['resid_std']:.2f}" if np.isfinite(geom["resid_std"]) else "resid=nan",
    ]
    if measure_window is not None:
        lines.append(f"measure_window={measure_window}")

    y_txt = 28
    for line in lines:
        cv2.putText(frame, line, (20, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (20, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 1, cv2.LINE_AA)
        y_txt += 28

    return frame


def build_mask_preview(frame_bgr, analysis):
    frame = frame_bgr.copy()
    x0 = int(analysis["roi_x0"])
    x1 = int(analysis["roi_x1"])
    roi = frame[:, x0:x1]
    mask = analysis["mask"]

    red = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    red[:, :, 2] = mask
    roi[:] = cv2.addWeighted(roi, 0.65, red, 0.55, 0)
    cv2.rectangle(frame, (x0, 0), (x1, frame.shape[0] - 1), (255, 0, 0), 2)
    return frame


# -----------------------------------------------------------------------------
# СОБЫТИЯ
# -----------------------------------------------------------------------------

def finalize_status(metrics):
    reasons = []

    if not np.isfinite(metrics["laser_y_median_px"]):
        reasons.append("NO_Y")
    if not np.isfinite(metrics["mask_pixels_mean"]) or metrics["mask_pixels_mean"] < STATUS_MIN_MASK_MEAN:
        reasons.append("LOW_MASK")
    if np.isfinite(metrics["laser_band_mean_px"]) and metrics["laser_band_mean_px"] > STATUS_MAX_BAND_MEAN:
        reasons.append("WIDE_BAND")
    if np.isfinite(metrics["laser_y_std_px"]) and metrics["laser_y_std_px"] > STATUS_MAX_Y_STD:
        reasons.append("UNSTABLE_Y")
    if np.isfinite(metrics["exg_resid_std"]) and metrics["exg_resid_std"] > STATUS_MAX_RESID_STD:
        reasons.append("NOISY_LINE")
    if np.isfinite(metrics["exg_inlier_fraction"]) and metrics["exg_inlier_fraction"] < STATUS_MIN_INLIER_FRACTION:
        reasons.append("LOW_INLIERS")
    if np.isfinite(metrics["exg_x_span_final"]) and metrics["exg_x_span_final"] < STATUS_MIN_X_SPAN:
        reasons.append("SHORT_LINE")
    if int(metrics["stable_frames"]) < MIN_GOOD_FRAMES:
        reasons.append("TOO_FEW_GOOD_FRAMES")
    if int(metrics["measure_frames"]) < MIN_GOOD_FRAMES:
        reasons.append("NO_CONSENSUS_GROUP")

    status = "OK" if not reasons else "BAD"
    return status, ";".join(reasons) if reasons else ""


# -----------------------------------------------------------------------------
# ОСНОВНОЙ ПРОХОД ПО ВИДЕО
# -----------------------------------------------------------------------------

def iter_video_files(video_dir: Path):
    if not video_dir.exists():
        return []
    allowed_exts = VIDEO_EXTS | IMAGE_EXTS
    return [p for p in sorted(video_dir.iterdir()) if p.is_file() and p.suffix.lower() in allowed_exts]


def process_video(
    video_path: Path,
    writer,
    manifest_frames,
    calibration_reports: list,
    *,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    gap_mm: float = DEFAULT_GAP_MM,
    aruco_dict_name: str = DEFAULT_ARUCO_DICT_NAME,
    expected_markers: int = DEFAULT_EXPECTED_MARKERS,
    initial_calibration_frame_count: int = DEFAULT_INITIAL_CALIBRATION_FRAMES,
    max_mean_abs_error_center_distance_mm: float = DEFAULT_MAX_MEAN_ABS_ERROR_CENTER_DISTANCE_MM,
    floor_height_coeffs=None,
    timing_stats: Optional[TimingStats] = None,
):
    timing = TimingStats()
    is_image_input = video_path.suffix.lower() in IMAGE_EXTS
    tmp_video_path = None
    min_event_frames_required = 1 if is_image_input else MIN_EVENT_FRAMES
    if is_image_input:
        with time_scope(timing, "pv.image_to_temp_video"):
            frame = load_image_frame_with_orientation(video_path)
            if frame is not None:
                tmp_video = video_path.with_suffix(".tmp_frame.mp4")
                tmp_video_path = tmp_video
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer_tmp = cv2.VideoWriter(str(tmp_video), fourcc, 30.0, (frame.shape[1], frame.shape[0]))
                if writer_tmp.isOpened():
                    for _ in range(3):
                        writer_tmp.write(frame)
                    writer_tmp.release()
        with time_scope(timing, "pv.video_capture_open"):
            cap = cv2.VideoCapture(str(tmp_video_path)) if tmp_video_path is not None else cv2.VideoCapture()
    else:
        with time_scope(timing, "pv.video_capture_open"):
            cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Не удалось открыть: {video_path.name}")
        pipeline_log(f"[{video_path.name}] не удалось открыть VideoCapture")
        pipeline_event({"stage": "open_video", "file": video_path.name, "ok": False})
        calibration_reports.append(
            {
                "video_file": video_path.name,
                "ok": False,
                "failure_reason": "cannot_open_video",
            }
        )
        if timing_stats is not None:
            timing_stats.merge(timing)
        log_timing_summary(timing, f"видео: {video_path.name} (не открыто)", video_file=video_path.name)
        return

    n_frames_hint = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w_hint = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h_hint = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    pipeline_log(
        f"[{video_path.name}] открыто видео: image_input={is_image_input}, "
        f"CAP_PROP_FRAME_COUNT≈{n_frames_hint}, size≈{int(w_hint)}x{int(h_hint)}"
    )
    pipeline_event(
        {
            "stage": "open_video",
            "file": video_path.name,
            "ok": True,
            "is_image_input": is_image_input,
            "frame_count_hint": float(n_frames_hint) if n_frames_hint else None,
            "width": float(w_hint) if w_hint else None,
            "height": float(h_hint) if h_hint else None,
        }
    )

    with time_scope(timing, "pv.homography_calibration"):
        cal_report = find_homography_for_video_analysis(
            cap,
            marker_size_mm=marker_size_mm,
            gap_mm=gap_mm,
            aruco_dict_name=aruco_dict_name,
            expected_markers=expected_markers,
            initial_frame_count=initial_calibration_frame_count,
            max_mean_abs_error_center_distance_mm=max_mean_abs_error_center_distance_mm,
            laser_detector=lambda f: bool(analyze_frame(f, timing=timing)["laser_detected"]),
            log_fn=pipeline_log,
        )
    h_i2w = None
    if cal_report.get("ok"):
        h_i2w = np.asarray(cal_report["homography_image_to_world"], dtype=np.float64)

    pipeline_log(
        f"[{video_path.name}] гомография: ok={bool(cal_report.get('ok'))} "
        f"method={cal_report.get('method')} failure={cal_report.get('failure_reason')}"
    )
    pipeline_event(
        {
            "stage": "homography_done",
            "file": video_path.name,
            "ok": bool(cal_report.get("ok")),
            "method": cal_report.get("method"),
            "failure_reason": cal_report.get("failure_reason"),
            "calibration_frame_index": cal_report.get("calibration_frame_index"),
            "mae_mm": cal_report.get("mean_abs_error_center_distance_mm"),
        }
    )

    calibration_reports.append(
        {
            "video_file": video_path.name,
            **sanitize_homography_report(cal_report),
        }
    )

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    numeric_id = extract_numeric_part(video_path.stem)
    frame_idx = 0
    event_idx = 0
    read_frames = 0

    laser_on = False
    gap_frames = 0
    event_frames = []
    event_metrics_rows = []

    def reset_event():
        nonlocal gap_frames, event_frames
        gap_frames = 0
        event_frames = []

    def finalize_event():
        nonlocal event_idx, event_frames
        if len(event_frames) < min_event_frames_required:
            pipeline_log(
                f"[{video_path.name}] отброшен всплеск лазера: кадров в серии={len(event_frames)} "
                f"< min_event_frames={min_event_frames_required}"
            )
            pipeline_event(
                {
                    "stage": "event_discarded_short_burst",
                    "file": video_path.name,
                    "frames_in_burst": len(event_frames),
                    "min_required": min_event_frames_required,
                }
            )
            return

        with time_scope(timing, "evt.pick_rep_and_metrics"):
            event_idx += 1
            good_frames, measure_frames, plateau_reason = select_measurement_frames(event_frames)
            source_frames = measure_frames
            rep = choose_representative_frame(source_frames)
            if rep is None and good_frames:
                rep = choose_representative_frame(good_frames)
            if rep is None:
                rep = choose_representative_frame(event_frames)
            if rep is None:
                pipeline_log(
                    f"[{video_path.name}] событие ev{event_idx}: нет репрезентативного кадра "
                    f"(plateau={plateau_reason})"
                )
                pipeline_event(
                    {
                        "stage": "event_no_representative",
                        "file": video_path.name,
                        "event_id": event_idx,
                        "plateau_reason": plateau_reason,
                    }
                )
                return

            ys = [f["analysis"]["y_weighted_exg"] for f in source_frames if np.isfinite(f["analysis"]["y_weighted_exg"])]
            y_masks = [f["analysis"]["y_mask_median"] for f in source_frames if np.isfinite(f["analysis"]["y_mask_median"])]
            y_ridges = [f["analysis"]["y_ridge_mean"] for f in source_frames if np.isfinite(f["analysis"]["y_ridge_mean"])]
            bands = [f["analysis"]["band_px"] for f in source_frames if np.isfinite(f["analysis"]["band_px"])]
            slopes = [f["analysis"]["slope_dy_dx"] for f in source_frames if np.isfinite(f["analysis"]["slope_dy_dx"])]
            masks = [f["analysis"]["mask_pixels"] for f in source_frames]
            resids = [f["analysis"]["geom"]["resid_std"] for f in source_frames if np.isfinite(f["analysis"]["geom"]["resid_std"])]
            inliers = [f["analysis"]["geom"]["inlier_fraction"] for f in source_frames if np.isfinite(f["analysis"]["geom"]["inlier_fraction"])]
            xspans = [f["analysis"]["geom"]["x_span_final"] for f in source_frames if np.isfinite(f["analysis"]["geom"]["x_span_final"])]

            metrics = {
                "video_file": video_path.name,
                "video_numeric_id": numeric_id,
                "event_id": event_idx,
                "start_frame": int(event_frames[0]["frame_idx"]),
                "end_frame": int(event_frames[-1]["frame_idx"]),
                "start_time_s": round(float(event_frames[0]["frame_idx"] / fps), 2),
                "end_time_s": round(float(event_frames[-1]["frame_idx"] / fps), 2),
                "frames_used": int(len(event_frames)),
                "stable_frames": int(len(good_frames)),
                "measure_frames": int(len(source_frames)),
                "plateau_reason": plateau_reason,
                "y_weighted_exg": safe_median(ys),
                "band_px": safe_mean(bands),
                "slope_dy_dx": safe_mean(slopes),
                "mask_pixels": safe_mean(masks),
                "exg_resid_std": safe_mean(resids),
                "exg_inlier_fraction": safe_mean(inliers),
                "exg_x_span_final": safe_mean(xspans),
                "laser_y_median_px": safe_median(ys),
                "laser_y_std_px": safe_std(ys),
                "laser_band_mean_px": safe_mean(bands),
                "mask_pixels_mean": safe_mean(masks),
            }

            status, fail_reason = finalize_status(metrics)
            if plateau_reason != "OK":
                fail_reason = f"{fail_reason};{plateau_reason}" if fail_reason else plateau_reason
                if len(source_frames) < MIN_GOOD_FRAMES:
                    status = "BAD"
            metrics["status"] = status
            metrics["fail_reason"] = fail_reason

        debug_name_base = f"{numeric_id}_ev{event_idx:03d}_{'ok' if status == 'OK' else 'bad'}"
        raw_frame_path = DEBUG_FRAMES_DIR / f"{debug_name_base}_frame_raw.png"
        debug_frame_path = DEBUG_FRAMES_DIR / f"{debug_name_base}_frame_debug.png"
        debug_mask_path = DEBUG_MASKS_DIR / f"{debug_name_base}_frame_mask.png"

        with time_scope(timing, "evt.imwrite_raw"):
            cv2.imwrite(str(raw_frame_path), rep["frame"])
        measure_window = None
        if source_frames:
            measure_window = f"{source_frames[0]['frame_idx']}..{source_frames[-1]['frame_idx']}"
        with time_scope(timing, "evt.draw_debug_overlay"):
            overlay = draw_debug_overlay(rep["frame"], rep["analysis"], event_idx, status, measure_window=measure_window)
        with time_scope(timing, "evt.build_mask_preview"):
            mask_preview = build_mask_preview(rep["frame"], rep["analysis"])
        with time_scope(timing, "evt.imwrite_debug_png"):
            cv2.imwrite(str(debug_frame_path), overlay)
            cv2.imwrite(str(debug_mask_path), mask_preview)

        with time_scope(timing, "evt.metrics_world_manifest"):
            roi_x0 = int(rep["analysis"]["roi_x0"])
            roi_x1 = int(rep["analysis"]["roi_x1"])
            y_weighted_exg = finite_or_none(metrics["y_weighted_exg"])
            y_ridge_mean = finite_or_none(rep["analysis"].get("y_ridge_mean"))
            y_mask_median = finite_or_none(rep["analysis"].get("y_mask_median"))
            k = finite_or_none(rep["analysis"]["geom"].get("k"))
            b = finite_or_none(rep["analysis"]["geom"].get("b"))
            bbox = rep["analysis"]["bbox"]
            bbox_x0 = finite_or_none(bbox[0])
            bbox_y0 = finite_or_none(bbox[1])
            bbox_x1 = finite_or_none(bbox[2])
            bbox_y1 = finite_or_none(bbox[3])

            metrics["label"] = debug_name_base
            metrics["raw_frame_path"] = str(raw_frame_path).replace("\\", "/")
            metrics["debug_frame_path"] = str(debug_frame_path).replace("\\", "/")
            metrics["debug_mask_path"] = str(debug_mask_path).replace("\\", "/")
            metrics["roi_x0"] = roi_x0
            metrics["roi_x1"] = roi_x1
            metrics["y_weighted_exg"] = y_weighted_exg
            metrics["y_ridge_mean"] = y_ridge_mean
            metrics["y_mask_median"] = y_mask_median
            metrics["y_gauss_subpixel"] = None
            metrics["line_k"] = k
            metrics["line_b"] = b
            line_center_x = None
            line_center_y = None
            if k is not None and b is not None:
                b_full = float(b) - float(k) * float(roi_x0)
                x_center = 0.5 * (float(roi_x0) + float(roi_x1))
                y_center = float(k) * x_center + b_full
                line_center_x = finite_or_none(x_center)
                line_center_y = finite_or_none(y_center)
            metrics["line_center_x"] = line_center_x
            metrics["line_center_y"] = line_center_y

            line_center_x_mm = None
            line_center_y_mm = None
            if h_i2w is not None and line_center_x is not None and line_center_y is not None:
                line_center_x_mm, line_center_y_mm = image_point_xy_to_world_mm(
                    float(line_center_x), float(line_center_y), h_i2w
                )
            metrics["homography_ok"] = 1 if h_i2w is not None else 0
            metrics["calibration_frame_idx"] = cal_report.get("calibration_frame_index")
            metrics["calibration_mae_mm"] = cal_report.get("mean_abs_error_center_distance_mm")
            metrics["calibration_method"] = cal_report.get("method") or ""
            metrics["calibration_failure_reason"] = cal_report.get("failure_reason") or ""
            metrics["calibration_failure_detail"] = cal_report.get("failure_detail") or ""
            metrics["line_center_x_mm"] = line_center_x_mm
            metrics["line_center_y_mm"] = line_center_y_mm

            xc_roi = 0.5 * (float(roi_x0) + float(roi_x1))
            metrics["y_weighted_exg_floor_mm"] = finite_or_none(
                real_floor_height_mm(floor_height_coeffs, xc_roi, y_weighted_exg, h_i2w)
            )
            metrics["y_ridge_mean_floor_mm"] = finite_or_none(
                real_floor_height_mm(floor_height_coeffs, xc_roi, y_ridge_mean, h_i2w)
            )
            metrics["y_mask_median_floor_mm"] = finite_or_none(
                real_floor_height_mm(floor_height_coeffs, xc_roi, y_mask_median, h_i2w)
            )
            metrics["y_gauss_subpixel_floor_mm"] = None
            metrics["line_center_floor_mm"] = finite_or_none(
                real_floor_height_mm(floor_height_coeffs, line_center_x, line_center_y, h_i2w)
            )

            metrics["bbox_x0"] = bbox_x0
            metrics["bbox_y0"] = bbox_y0
            metrics["bbox_x1"] = bbox_x1
            metrics["bbox_y1"] = bbox_y1
            event_metrics_rows.append(metrics)

            pipeline_log(
                f"[{video_path.name}] событие ev{event_idx} ({debug_name_base}): status={status} "
                f"frames {metrics['start_frame']}..{metrics['end_frame']}, plateau={plateau_reason}, "
                f"measure_frames={len(source_frames)}, stable={len(good_frames)} → файлы raw/debug/mask записаны"
            )
            pipeline_event(
                {
                    "stage": "event_finalized",
                    "file": video_path.name,
                    "event_id": event_idx,
                    "label": debug_name_base,
                    "status": status,
                    "start_frame": metrics["start_frame"],
                    "end_frame": metrics["end_frame"],
                    "plateau_reason": plateau_reason,
                    "measure_frames": len(source_frames),
                    "stable_frames": len(good_frames),
                    "raw_frame_path": metrics["raw_frame_path"],
                    "debug_frame_path": metrics["debug_frame_path"],
                }
            )

            manifest_frames.append(
                {
                    "label": debug_name_base,
                    "videoFile": video_path.name,
                    "rawFramePath": metrics["raw_frame_path"],
                    "debugFramePath": metrics["debug_frame_path"],
                    "debugMaskPath": metrics["debug_mask_path"],
                    "roiX0": roi_x0,
                    "roiX1": roi_x1,
                    "yWeightedExg": y_weighted_exg,
                    "yRidgeMean": y_ridge_mean,
                    "yMaskMedian": y_mask_median,
                    "yGaussSubpixel": metrics["y_gauss_subpixel"],
                    "yWeightedExgFloorMm": metrics["y_weighted_exg_floor_mm"],
                    "yRidgeMeanFloorMm": metrics["y_ridge_mean_floor_mm"],
                    "yMaskMedianFloorMm": metrics["y_mask_median_floor_mm"],
                    "yGaussSubpixelFloorMm": metrics["y_gauss_subpixel_floor_mm"],
                    "lineCenterFloorMm": metrics["line_center_floor_mm"],
                    "lineK": k,
                    "lineB": b,
                    "lineCenterX": line_center_x,
                    "lineCenterY": line_center_y,
                    # serde rename_all camelCase: line_center_x_mm → lineCenterXMm
                    "lineCenterXMm": line_center_x_mm,
                    "lineCenterYMm": line_center_y_mm,
                    "floorHeightA": (float(floor_height_coeffs.a) if floor_height_coeffs is not None else None),
                    "floorHeightB": (float(floor_height_coeffs.b) if floor_height_coeffs is not None else None),
                    "floorHeightC": (float(floor_height_coeffs.c) if floor_height_coeffs is not None else None),
                    "homographyOk": bool(h_i2w is not None),
                    "calibrationFrameIdx": cal_report.get("calibration_frame_index"),
                    "calibrationMaeMm": cal_report.get("mean_abs_error_center_distance_mm"),
                    "calibrationMethod": cal_report.get("method"),
                    "calibrationFailureReason": cal_report.get("failure_reason"),
                    "homographyImageToWorld": cal_report.get("homography_image_to_world")
                    if cal_report.get("ok")
                    else None,
                    "hSource": "centers" if cal_report.get("ok") else None,
                    "bboxX0": bbox_x0,
                    "bboxY0": bbox_y0,
                    "bboxX1": bbox_x1,
                    "bboxY1": bbox_y1,
                    "plateauReason": plateau_reason,
                    "measureFrames": int(len(source_frames)),
                    "stableFrames": int(len(good_frames)),
                }
            )

    pipeline_log(
        f"[{video_path.name}] основной проход: FRAME_STRIDE={FRAME_STRIDE}, "
        f"MAX_GAP_FRAMES={MAX_GAP_FRAMES}, fps={fps}"
    )

    while True:
        with time_scope(timing, "pv.cap_read_main_loop"):
            ret, frame = cap.read()
        if not ret:
            break
        read_frames += 1

        frame_idx += 1
        if frame_idx % FRAME_STRIDE != 0:
            continue

        if read_frames % 600 == 0:
            pipeline_log(
                f"[{video_path.name}] прогресс: прочитано кадров с диска={read_frames}, "
                f"анализируемый индекс={frame_idx}, laser_on={laser_on}"
            )

        analysis = analyze_frame(frame, timing=timing)
        laser_detected = analysis["laser_detected"]

        if laser_detected:
            if not laser_on:
                laser_on = True
                reset_event()
                pipeline_log(f"[{video_path.name}] начало серии лазера: frame_idx={frame_idx} (после stride)")

            gap_frames = 0
            with time_scope(timing, "pv.event_frame_copy"):
                frame_stored = frame.copy()
            event_frames.append(
                {
                    "frame_idx": frame_idx,
                    "frame": frame_stored,
                    "analysis": analysis,
                }
            )
        else:
            if laser_on:
                gap_frames += 1
                if gap_frames <= MAX_GAP_FRAMES:
                    continue
                laser_on = False
                pipeline_log(
                    f"[{video_path.name}] конец серии лазера (gap): последний frame_idx в серии ≈ "
                    f"{event_frames[-1]['frame_idx'] if event_frames else '?'}"
                )
                finalize_event()

    if laser_on:
        laser_on = False
        pipeline_log(f"[{video_path.name}] финализация последней серии лазера по EOF")
        finalize_event()

    pipeline_log(
        f"[{video_path.name}] конец основного прохода: прочитано кадров={read_frames}, "
        f"событий в CSV={len(event_metrics_rows)}"
    )
    pipeline_event(
        {
            "stage": "video_pass_done",
            "file": video_path.name,
            "read_frames_total": read_frames,
            "events_written": len(event_metrics_rows),
        }
    )

    with time_scope(timing, "pv.csv_writer_rows"):
        for row in event_metrics_rows:
            out_row = {k: round_for_csv(row.get(k, None)) for k in writer.fieldnames}
            writer.writerow(out_row)

    if timing_stats is not None:
        timing_stats.merge(timing)
    log_timing_summary(timing, f"видео: {video_path.name}", video_file=video_path.name)

    cap.release()


def main():
    open_pipeline_logging()
    try:
        _main_inner()
    finally:
        close_pipeline_logging()


def _main_inner():
    payload = read_stdin_payload()
    marker_size_mm = float(payload.get("markerSizeMm", DEFAULT_MARKER_SIZE_MM))
    gap_mm = float(payload.get("gapMm", DEFAULT_GAP_MM))
    aruco_dict_name = str(payload.get("arucoDictName", DEFAULT_ARUCO_DICT_NAME))
    expected_markers = int(payload.get("expectedMarkers", DEFAULT_EXPECTED_MARKERS))
    initial_calibration_frame_count = int(
        payload.get("initialCalibrationFrameCount", DEFAULT_INITIAL_CALIBRATION_FRAMES)
    )
    max_mean_abs_error_center_distance_mm = float(
        payload.get("maxMeanAbsErrorCenterDistanceMm", DEFAULT_MAX_MEAN_ABS_ERROR_CENTER_DISTANCE_MM)
    )

    pipeline_log(
        f"параметры: marker_mm={marker_size_mm} gap_mm={gap_mm} dict={aruco_dict_name} "
        f"expected_markers={expected_markers} initial_cal_frames={initial_calibration_frame_count} "
        f"max_mae_mm={max_mean_abs_error_center_distance_mm}"
    )
    pipeline_event(
        {
            "stage": "config",
            "markerSizeMm": marker_size_mm,
            "gapMm": gap_mm,
            "arucoDictName": aruco_dict_name,
            "expectedMarkers": expected_markers,
            "initialCalibrationFrameCount": initial_calibration_frame_count,
            "maxMeanAbsErrorCenterDistanceMm": max_mean_abs_error_center_distance_mm,
            "payload_inputs": payload.get("inputs"),
            "outDir": payload.get("outDir"),
        }
    )

    run_timing = TimingStats()
    with time_scope(run_timing, "main.load_floor_height"):
        floor_height_coeffs = load_floor_height_coeffs(marker_size_mm, gap_mm)
    pipeline_log(f"height_model / плоскость пола: {'OK' if floor_height_coeffs is not None else 'нет (coeffs=None)'}")

    video_dir = Path(VIDEO_DIR)
    video_files = iter_video_files(video_dir)
    if not video_files:
        raise FileNotFoundError(f"В папке '{VIDEO_DIR}' не найдено видео/изображений")

    pipeline_log(f"файлов к обработке: {len(video_files)} → {[p.name for p in video_files]}")
    pipeline_event({"stage": "video_list", "count": len(video_files), "files": [p.name for p in video_files]})

    DEBUG_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_MASKS_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "video_file",
        "video_numeric_id",
        "event_id",
        "start_frame",
        "end_frame",
        "start_time_s",
        "end_time_s",
        "frames_used",
        "stable_frames",
        "measure_frames",
        "plateau_reason",
        "status",
        "fail_reason",
        "y_weighted_exg",
        "laser_y_median_px",
        "y_ridge_mean",
        "y_gauss_subpixel",
        "line_center_y",
        "band_px",
        "slope_dy_dx",
        "mask_pixels",
        "exg_resid_std",
        "exg_inlier_fraction",
        "exg_x_span_final",
        "laser_y_std_px",
        "laser_band_mean_px",
        "mask_pixels_mean",
        "label",
        "raw_frame_path",
        "debug_frame_path",
        "debug_mask_path",
        "roi_x0",
        "roi_x1",
        "y_mask_median",
        "line_k",
        "line_b",
        "line_center_x",
        "homography_ok",
        "calibration_frame_idx",
        "calibration_mae_mm",
        "calibration_method",
        "calibration_failure_reason",
        "calibration_failure_detail",
        "line_center_x_mm",
        "line_center_y_mm",
        "y_weighted_exg_floor_mm",
        "y_ridge_mean_floor_mm",
        "y_mask_median_floor_mm",
        "y_gauss_subpixel_floor_mm",
        "line_center_floor_mm",
        "bbox_x0",
        "bbox_y0",
        "bbox_x1",
        "bbox_y1",
    ]

    manifest_frames = []
    calibration_reports: list = []
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for video_path in video_files:
            process_video(
                video_path,
                writer,
                manifest_frames,
                calibration_reports,
                marker_size_mm=marker_size_mm,
                gap_mm=gap_mm,
                aruco_dict_name=aruco_dict_name,
                expected_markers=expected_markers,
                initial_calibration_frame_count=initial_calibration_frame_count,
                max_mean_abs_error_center_distance_mm=max_mean_abs_error_center_distance_mm,
                floor_height_coeffs=floor_height_coeffs,
                timing_stats=run_timing,
            )
            print(f"Готово: {video_path.name}")

    with time_scope(run_timing, "main.write_manifest_and_homography_json"):
        with open("analysis_manifest.json", "w", encoding="utf-8") as mf:
            json.dump({"frames": manifest_frames}, mf, ensure_ascii=False, indent=2)

        with open("homography_calibration.json", "w", encoding="utf-8") as hf:
            json.dump(
                {
                    "markerSizeMm": marker_size_mm,
                    "gapMm": gap_mm,
                    "arucoDictName": aruco_dict_name,
                    "expectedMarkers": expected_markers,
                    "initialCalibrationFrameCount": initial_calibration_frame_count,
                    "maxMeanAbsErrorCenterDistanceMm": max_mean_abs_error_center_distance_mm,
                    "floorHeightPlane": (
                        {
                            "a": floor_height_coeffs.a,
                            "b": floor_height_coeffs.b,
                            "c": floor_height_coeffs.c,
                        }
                        if floor_height_coeffs is not None
                        else None
                    ),
                    "videos": calibration_reports,
                },
                hf,
                ensure_ascii=False,
                indent=2,
            )

    timing_txt = Path.cwd() / "cv_pipeline_timing.txt"
    log_timing_summary(run_timing, "ВСЕГО по прогону (все видео + main)")
    write_timing_file(timing_txt, run_timing, "run_total_all_videos")
    pipeline_log(f"сводка времени записана: {timing_txt}")
    pipeline_event({"stage": "timing_file", "path": str(timing_txt), "breakdown": run_timing.as_json_dict()})

    print("\nСохранено:")
    print(f"  CSV: {OUTPUT_CSV}")
    print("  Manifest: analysis_manifest.json")
    print("  Homography: homography_calibration.json")
    print(f"  Debug frames: {DEBUG_FRAMES_DIR}")
    print(f"  Debug masks: {DEBUG_MASKS_DIR}")
    cwd = Path.cwd()
    print(f"  Лог пайплайна: {cwd / 'cv_pipeline_log.txt'}")
    print(f"  События (JSONL): {cwd / 'cv_pipeline_events.jsonl'}")
    print(f"  Разбивка времени: {cwd / 'cv_pipeline_timing.txt'}")
    pipeline_log(
        f"итого: manifest кадров={len(manifest_frames)}, отчётов гомографии={len(calibration_reports)}"
    )
    pipeline_event(
        {
            "stage": "run_complete",
            "manifest_frames": len(manifest_frames),
            "calibration_reports": len(calibration_reports),
        }
    )


if __name__ == "__main__":
    main()
