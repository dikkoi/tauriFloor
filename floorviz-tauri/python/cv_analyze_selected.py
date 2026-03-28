#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import datetime
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
try:
    from PIL import Image, ImageOps
except Exception:
    Image = None
    ImageOps = None

from aruco_calibration import find_homography_for_video_analysis

# =========================
# ЛОГ ПРОГОНА (cwd = папка openCV/.runs/cv/<stem>__HHMMSS/ или bulk_HHMMSS/)
# =========================
_pipeline_log_fp = None
_pipeline_jsonl_fp = None

# UI progress (Tauri): одна строка stdout = одно JSON-событие с префиксом (остальной stdout не трогаем).
FLOORVIZ_CV_UI_PREFIX = "__FLOORVIZ_CV__"
_last_cv_ui_run_id: str = ""


def emit_cv_ui_event(run_id: Optional[str], **kwargs) -> None:
    """Событие для Rust → Tauri emit (не смешивать с обычными print)."""
    rid = (run_id or "").strip()
    if not rid:
        return
    payload = {"schemaVersion": 1, "channel": "cv-progress", "runId": rid, **kwargs}
    sys.stdout.write(FLOORVIZ_CV_UI_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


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
        "#   af.*   — внутри analyze_frame (маска, компоненты, линия по точкам маски)",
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


def open_cv_video_writer_mp4_for_webview(
    out_path: Path, fps: float, frame_size: Tuple[int, int]
) -> Optional[cv2.VideoWriter]:
    """
    MP4 для просмотра в Chromium/WebView: контейнер .mp4 с fourcc mp4v (MPEG-4 Part 2)
    часто даёт «no supported streams» в FFmpegDemuxer. Нужен H.264 (avc1 и аналоги).
    Пробуем кодеки по очереди; последний — mp4v только как запасной вариант.
    """
    w, h = int(frame_size[0]), int(frame_size[1])
    candidates = [
        ("avc1", "H.264 avc1"),
        ("H264", "H.264"),
        ("X264", "x264"),
        ("mp4v", "MPEG-4 Part 2 (fallback, в WebView может не декодироваться)"),
    ]
    for fourcc_str, label in candidates:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        vw = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
        if vw.isOpened():
            pipeline_log(f"VideoWriter {out_path.name}: {fourcc_str} ({label})")
            return vw
        vw.release()
    pipeline_log(f"VideoWriter: не удалось открыть запись для {out_path.name} (ни один fourcc)")
    return None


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
# ПАРАМЕТРЫ ДЕТЕКТА (значения по умолчанию; переопределяются из JSON stdin)
# =========================
FRAME_STRIDE = 1
MIN_POINTS_FOR_FIT = 12
MIN_COMPONENT_AREA = 20


@dataclass
class AnalyzeConfig:
    """Параметры прогона: задаются из UI через stdin JSON."""

    center_roi_frac: float = 0.40
    roi_y_start_frac: float = 0.0
    roi_y_end_frac: float = 1.0
    min_g: int = 60
    exg_threshold: int = 60
    min_mask_pixels: int = 120
    max_gap_frames: int = 1
    min_event_frames: int = 2
    min_good_frames: int = 3
    save_debug_png_ok: bool = True
    save_debug_png_bad: bool = True
    save_debug_mask: bool = True
    save_debug_video: bool = False
    # resid_std в cv_pipeline_log: compact = одна строка/кадр; verbose = много строк (отладка).
    log_resid_std_per_frame: bool = True
    log_resid_std_verbose: bool = False
    # Округление float в текстовом логе и в JSON resid_trace (2–8).
    log_pipeline_float_decimals: int = 4
    # Отрыв G от R/B для cond_core маски (0 = старое поведение g>=r; настраивается из UI).
    core_g_margin: int = 0
    # Shape-фильтр: минимальный aspect ratio (w/h) и площадь компоненты-кандидата.
    min_laser_aspect_ratio: float = 3.0
    min_laser_area: int = 80
    # Текст основного правила маски; запасной текст — laser_fallback_rule; иначе аварийный (min_g+exg|core).
    laser_pixel_rule: str = ""
    laser_fallback_rule: str = ""


_cfg = AnalyzeConfig()

# Кэш распарсенных правил (обновляется в apply_config_from_payload)
_laser_rule_ast_cache = None
_laser_rule_parse_error: Optional[str] = None
_laser_fallback_ast_cache = None
_laser_fallback_parse_error: Optional[str] = None

# Последняя сборка маски (для оверлея)
_MASK_META: dict = {"mode": "emergency", "short": ""}


def _sync_laser_rules_from_config() -> None:
    global _laser_rule_ast_cache, _laser_rule_parse_error
    global _laser_fallback_ast_cache, _laser_fallback_parse_error
    _laser_rule_ast_cache = None
    _laser_rule_parse_error = None
    _laser_fallback_ast_cache = None
    _laser_fallback_parse_error = None
    t = (_cfg.laser_pixel_rule or "").strip()
    if t:
        try:
            from cv_rule_expression import parse_rule_with_human_normalize

            _laser_rule_ast_cache = parse_rule_with_human_normalize(t)
        except Exception as e:
            _laser_rule_parse_error = str(e)
            print(f"[cv_analyze] laser primary rule parse error: {e}", file=sys.stderr)
    t2 = (_cfg.laser_fallback_rule or "").strip()
    if t2:
        try:
            from cv_rule_expression import parse_rule_with_human_normalize

            _laser_fallback_ast_cache = parse_rule_with_human_normalize(t2)
        except Exception as e:
            _laser_fallback_parse_error = str(e)
            print(f"[cv_analyze] laser fallback rule parse error: {e}", file=sys.stderr)


def _truncate_rule_text(s: str, max_len: int = 72) -> str:
    s = (s or "").replace("\n", " ").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def apply_config_from_payload(payload: dict) -> None:
    """Читает camelCase из Tauri и обновляет глобальный _cfg."""
    global _cfg, FRAME_STRIDE
    w_pct = float(payload.get("roiCenterWidthPercent", 40.0))
    y0_pct = float(payload.get("roiYStartPercent", 0.0))
    y1_pct = float(payload.get("roiYEndPercent", 100.0))
    y0f = max(0.0, min(100.0, y0_pct)) / 100.0
    y1f = max(0.0, min(100.0, y1_pct)) / 100.0
    if y1f <= y0f:
        y1f = min(1.0, y0f + 1e-6)

    def _b(key: str, default: bool) -> bool:
        v = payload.get(key)
        if v is None:
            return default
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "on")
        return default

    def _i(key: str, default: int) -> int:
        v = payload.get(key)
        if v is None:
            return default
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    _cfg = AnalyzeConfig(
        center_roi_frac=max(0.02, min(1.0, w_pct / 100.0)),
        roi_y_start_frac=y0f,
        roi_y_end_frac=y1f,
        min_g=int(payload.get("minG", 60)),
        exg_threshold=int(payload.get("exgThreshold", 60)),
        min_mask_pixels=int(payload.get("minMaskPixels", 120)),
        max_gap_frames=max(0, int(payload.get("maxGapFrames", 1))),
        min_event_frames=max(1, int(payload.get("minEventFrames", 2))),
        min_good_frames=max(1, int(payload.get("minGoodFrames", 3))),
        save_debug_png_ok=_b("saveDebugPngOk", True),
        save_debug_png_bad=_b("saveDebugPngBad", True),
        save_debug_mask=_b("saveDebugMask", True),
        save_debug_video=_b("saveDebugVideo", False),
        log_resid_std_per_frame=_b("logResidStdPerFrame", True),
        log_resid_std_verbose=_b("logResidStdVerbose", False),
        log_pipeline_float_decimals=max(2, min(8, _i("logPipelineFloatDecimals", 4))),
        core_g_margin=max(0, _i("coreGMargin", 0)),
        min_laser_aspect_ratio=max(0.0, float(payload.get("minLaserAspectRatio", 3.0))),
        min_laser_area=max(0, _i("minLaserArea", 80)),
        laser_pixel_rule=str(payload.get("laserPixelRule") or "").strip(),
        laser_fallback_rule=str(payload.get("laserFallbackRule") or "").strip(),
    )
    FRAME_STRIDE = max(1, _i("frameStride", 1))
    _sync_laser_rules_from_config()


# =========================
# ЛОГИКА СОБЫТИЯ / ПЛАТО
# =========================
# Вертикальная область поиска задаётся только ROI (roi_y_start/end_frac, center_roi_frac).
# Дополнительных порогов по Y в координатах ROI нет — иначе конфликт со смещением ROI.

PLATEAU_MAX_BAND_PX = 35.0
PLATEAU_MAX_RESID_STD = 3.5
PLATEAU_MIN_INLIER_FRACTION = 0.60
PLATEAU_MAX_COMPONENT_HEIGHT = 80
# Единый минимальный размах линии по X (пиксели ROI) — кадр plateau и итоговый статус.
LINE_QUALITY_MIN_X_SPAN_PX = 90.0
Y_CONSENSUS_SPAN = 3.5

# Калибровка ArUco / гомография при анализе видео
# Источник правды — Rust payload; эти значения только аварийный fallback.
EMERGENCY_FALLBACK_MARKER_SIZE_MM = 30.0
EMERGENCY_FALLBACK_GAP_MM = 60.0
EMERGENCY_FALLBACK_ARUCO_DICT_NAME = "DICT_4X4_50"
EMERGENCY_FALLBACK_EXPECTED_MARKERS = 4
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


def _payload_float(payload: dict, key: str, fallback: float) -> float:
    """Reads required float from payload; uses fallback only as emergency guard."""
    if key in payload:
        return float(payload[key])
    pipeline_log(f"[warn] отсутствует payload['{key}'], применён аварийный fallback={fallback}")
    return float(fallback)


def _payload_int(payload: dict, key: str, fallback: int) -> int:
    """Reads required int from payload; uses fallback only as emergency guard."""
    if key in payload:
        return int(payload[key])
    pipeline_log(f"[warn] отсутствует payload['{key}'], применён аварийный fallback={fallback}")
    return int(fallback)


def _payload_str(payload: dict, key: str, fallback: str) -> str:
    """Reads required string from payload; uses fallback only as emergency guard."""
    if key in payload:
        return str(payload[key])
    pipeline_log(f"[warn] отсутствует payload['{key}'], применён аварийный fallback={fallback}")
    return str(fallback)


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
# Порог по маске — тот же, что _cfg.min_mask_pixels (см. finalize_status).
STATUS_MAX_BAND_MEAN = 40
STATUS_MAX_Y_STD = 1.25
STATUS_MAX_RESID_STD = 3.5
STATUS_MIN_INLIER_FRACTION = 0.60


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


def _utc_now_iso8601() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _detect_git_commit() -> Optional[str]:
    """Best-effort git commit lookup; returns None if unavailable."""
    env_commit = os.environ.get("GIT_COMMIT") or os.environ.get("VCS_COMMIT") or os.environ.get("COMMIT_SHA")
    if env_commit:
        return str(env_commit).strip() or None
    try:
        script_dir = Path(__file__).resolve().parent
        root = script_dir
        for _ in range(8):
            if (root / ".git").exists():
                break
            if root.parent == root:
                break
            root = root.parent
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _resolve_tool_version(payload: dict) -> str:
    for k in ("toolVersion", "appVersion", "version"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return "cv_analyze_selected.py"


def _resolve_manifest_schema_path() -> Path:
    script_dir = Path(__file__).resolve().parent
    for base in [script_dir] + list(script_dir.parents):
        candidate = base / "contracts" / "analysis_manifest.schema.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Не найден contracts/analysis_manifest.schema.json")


def _validate_manifest_v2_minimal(manifest_obj: dict) -> None:
    """Проверка структуры v2 без jsonschema (если пакет не установлен)."""
    if not isinstance(manifest_obj, dict):
        raise ValueError("analysis_manifest: ожидается объект JSON")
    mv = manifest_obj.get("manifestVersion")
    if mv is None or str(mv).strip() == "":
        raise ValueError("analysis_manifest: нет manifestVersion")
    if str(mv) not in ("2", "2.0"):
        raise ValueError(f"analysis_manifest: неподдерживаемый manifestVersion: {mv!r}")
    if not isinstance(manifest_obj.get("runMeta"), dict):
        raise ValueError("analysis_manifest: runMeta должен быть объектом")
    if not isinstance(manifest_obj.get("calibration"), dict):
        raise ValueError("analysis_manifest: calibration должен быть объектом")
    ev = manifest_obj.get("events")
    if not isinstance(ev, list):
        raise ValueError("analysis_manifest: events должен быть массивом")


def validate_manifest_v2_or_raise(manifest_obj: dict) -> None:
    try:
        import jsonschema
    except Exception:
        _validate_manifest_v2_minimal(manifest_obj)
        print(
            "[cv_analyze] пакет jsonschema не найден — выполнена минимальная проверка manifest. "
            "Полная проверка по JSON Schema: pip install jsonschema "
            "(см. floorviz-tauri/python/requirements.txt или openCV/requirements.txt).",
            file=sys.stderr,
        )
        return
    schema_path = _resolve_manifest_schema_path()
    schema_raw = schema_path.read_text(encoding="utf-8")
    schema = json.loads(schema_raw)
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(manifest_obj), key=lambda e: list(e.path))
    if not errors:
        return
    top = errors[0]
    path_str = ".".join(str(p) for p in top.path) or "<root>"
    raise ValueError(f"analysis_manifest v2 не прошёл schema validation: {path_str}: {top.message}")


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
    global _MASK_META
    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)

    exg = 2 * g - r - b
    intensity = r + g + b

    mg = _cfg.min_g
    et = _cfg.exg_threshold
    gm = _cfg.core_g_margin
    cond_exg = (g >= mg) & (exg >= et)
    cond_core = (intensity >= 600) & (g >= 230) & (g >= r + gm) & (g >= b + gm)

    emergency_mask = (cond_exg | cond_core).astype(np.uint8) * 255
    em_short = f"emergency: minG={mg} exg>={et} | core"

    mask = emergency_mask
    _MASK_META = {"mode": "emergency", "short": em_short}

    primary_txt = (_cfg.laser_pixel_rule or "").strip()
    fb_txt = (_cfg.laser_fallback_rule or "").strip()

    def _apply_rule_ast(ast, rule_txt: str, mode_key: str) -> bool:
        global _MASK_META
        nonlocal mask
        try:
            from cv_pixel_metric_maps import compute_metric_maps_lazy
            from cv_rule_expression import collect_metrics, eval_ast_maps

            metrics = set(collect_metrics(ast))
            maps = compute_metric_maps_lazy(roi_bgr, metrics)
            rule_bool = eval_ast_maps(ast, maps)
            mask = np.asarray(rule_bool, dtype=np.uint8) * 255
            _MASK_META = {
                "mode": mode_key,
                "short": _truncate_rule_text(rule_txt),
            }
            return True
        except Exception as e:
            print(f"[cv_analyze] laser rule eval error ({mode_key}): {e}", file=sys.stderr)
            return False

    used = False
    if primary_txt and _laser_rule_ast_cache is not None:
        if _apply_rule_ast(_laser_rule_ast_cache, primary_txt, "custom_primary"):
            used = True
    if not used and fb_txt and _laser_fallback_ast_cache is not None:
        if _apply_rule_ast(_laser_fallback_ast_cache, fb_txt, "custom_fallback"):
            used = True
    if not used:
        mask = emergency_mask
        _MASK_META = {"mode": "emergency", "short": em_short}

    mask = cv2.medianBlur(mask, 5)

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

def fit_line_simple(xs, ys):
    if len(xs) < 2:
        return np.nan, np.nan
    k, b = np.polyfit(xs, ys, 1)
    return float(k), float(b)


def collapse_laser_mask_to_column_centers(
    xs: np.ndarray,
    ys: np.ndarray,
    exg_roi: np.ndarray,
    *,
    exg_weighted: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Сжимает все пиксели маски до одной точки на столбец ROI.

    Иначе robust_line_from_points получает тысячи точек по толщине полосы, и
    resid_std отражает толщину (~разброс по y в столбце), а не отклонение
    центра линии от прямой. Медиана y по столбцу или взвешенное по ExG среднее
    даёт один «центр линии» на x — тогда resid_std измеряет прямолинейность/шум.
    """
    if len(xs) == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    xs_i = xs.astype(np.int64, copy=False)
    ys_i = ys.astype(np.int64, copy=False)
    ux = np.unique(xs_i)
    col_xs = np.empty(len(ux), dtype=np.float32)
    col_ys = np.empty(len(ux), dtype=np.float32)
    for i, cx in enumerate(ux):
        m = xs_i == cx
        ycol = ys_i[m]
        if exg_weighted:
            w = exg_roi[ycol, cx].astype(np.float64)
            np.maximum(w, 0.0, out=w)
            sw = float(w.sum())
            if sw > 1e-12:
                col_ys[i] = float((ycol.astype(np.float64) * w).sum() / sw)
            else:
                col_ys[i] = float(np.median(ycol))
        else:
            col_ys[i] = float(np.median(ycol))
        col_xs[i] = float(cx)
    return col_xs, col_ys


def robust_line_from_points(xs, ys, scores=None):
    """
    Двухступенчатая робастная линия: Y-фильтр → OLS → отсечение выбросов по |resid| → OLS.
    Точки (x,y) — в координатах ROI; в analyze_frame подаётся по одной точке на столбец
    (collapse_laser_mask_to_column_centers), чтобы resid_std отражал прямолинейность центра,
    а не толщину полосы маски.
    resid_std = population std (ddof=0) остатков финальной подгонки.
    В geom всегда кладётся resid_trace — подробности для cv_pipeline_log.txt.
    """
    n_raw = int(len(xs))
    trace: dict = {"n_raw": n_raw, "min_points_for_fit": MIN_POINTS_FOR_FIT}

    def _fail(status: str, **geom_extra):
        g = {
            "status": status,
            "n_raw": n_raw,
            "n_stage1": int(geom_extra.get("n_stage1", 0)),
            "n_final": int(geom_extra.get("n_final", 0)),
            "k": np.nan,
            "b": np.nan,
            "resid_std": np.nan,
            "inlier_fraction": geom_extra.get("inlier_fraction", np.nan),
            "x_span_final": np.nan,
            "resid_trace": trace,
        }
        g.update({k: v for k, v in geom_extra.items() if k not in ("n_stage1", "n_final", "inlier_fraction")})
        if "n_stage1" in geom_extra:
            g["n_stage1"] = int(geom_extra["n_stage1"])
        if "n_final" in geom_extra:
            g["n_final"] = int(geom_extra["n_final"])
        if "inlier_fraction" in geom_extra:
            g["inlier_fraction"] = geom_extra["inlier_fraction"]
        return g

    if n_raw == 0:
        trace["exit"] = "NO_POINTS"
        return _fail("NO_POINTS")

    xs_a = np.asarray(xs, dtype=np.float64)
    ys_a = np.asarray(ys, dtype=np.float64)

    med_y = float(np.median(ys_a))
    mad_y = float(np.median(np.abs(ys_a - med_y)))
    thr_y = max(8.0, 3.0 * mad_y)
    trace["stage1_median_y"] = med_y
    trace["stage1_mad_y"] = mad_y
    trace["stage1_thr_y"] = float(thr_y)

    keep1 = np.abs(ys_a - med_y) <= thr_y
    xs1 = xs_a[keep1]
    ys1 = ys_a[keep1]
    n1 = int(len(xs1))
    trace["n_stage1"] = n1
    trace["n_dropped_y_filter"] = n_raw - n1

    if n1 < MIN_POINTS_FOR_FIT:
        trace["exit"] = "TOO_FEW_STAGE1"
        return _fail("TOO_FEW_STAGE1", n_stage1=n1)

    k_pre, b_pre = fit_line_simple(xs1, ys1)
    resid = ys1 - (k_pre * xs1 + b_pre)
    med_res = float(np.median(resid))
    mad_r = float(np.median(np.abs(resid - med_res)))
    thr_r = max(4.0, 3.0 * mad_r)
    trace["stage1a_k_pre"] = float(k_pre)
    trace["stage1a_b_pre"] = float(b_pre)
    trace["stage1a_resid_median"] = med_res
    trace["stage1a_resid_mad"] = mad_r
    trace["stage1a_thr_r"] = float(thr_r)
    trace["stage1a_resid_min"] = float(np.min(resid))
    trace["stage1a_resid_max"] = float(np.max(resid))
    trace["stage1a_resid_std_pop_ddof0"] = float(np.std(resid, ddof=0))

    keep2 = np.abs(resid) <= thr_r
    xs2 = xs1[keep2]
    ys2 = ys1[keep2]
    n2 = int(len(xs2))
    trace["n_after_robust_mask"] = n2
    trace["n_dropped_resid_mask"] = n1 - n2
    inlier_frac = float(n2 / max(1, n_raw))
    trace["inlier_frac_vs_n_raw"] = inlier_frac

    if n2 < MIN_POINTS_FOR_FIT:
        trace["exit"] = "TOO_FEW_FINAL"
        return _fail("TOO_FEW_FINAL", n_stage1=n1, n_final=n2, inlier_fraction=inlier_frac)

    k, b = fit_line_simple(xs2, ys2)
    resid2 = ys2 - (k * xs2 + b)
    resid_std_val = safe_std(resid2.tolist())
    x_span = float(xs2.max() - xs2.min()) if n2 else np.nan
    rs_float = float(resid_std_val) if np.isfinite(resid_std_val) else np.nan
    trace["xs_final_min"] = float(xs2.min())
    trace["xs_final_max"] = float(xs2.max())

    trace["final_k"] = float(k)
    trace["final_b"] = float(b)
    trace["n_final"] = n2
    trace["resid2_n"] = n2
    trace["resid2_min"] = float(np.min(resid2))
    trace["resid2_max"] = float(np.max(resid2))
    trace["resid2_mean"] = float(np.mean(resid2))
    trace["resid2_std_pop_ddof0"] = float(np.std(resid2, ddof=0))
    trace["resid_std_reported"] = rs_float
    trace["resid_std_formula"] = "safe_std(resid2.tolist()) == np.std(resid2, ddof=0)"
    r2s = trace["resid2_std_pop_ddof0"]
    trace["resid_std_safe_std_matches_np"] = bool(
        np.isfinite(resid_std_val) and np.isfinite(r2s) and abs(float(resid_std_val) - r2s) < 1e-12
    )
    med2 = float(np.median(resid2))
    trace["resid2_median"] = med2
    trace["resid2_median_abs_dev"] = float(np.median(np.abs(resid2 - med2)))
    trace["x_span_final"] = x_span
    trace["exit"] = "OK"
    trace["plateau_gate_resid_std_max"] = PLATEAU_MAX_RESID_STD
    trace["plateau_resid_pass"] = bool(np.isfinite(rs_float) and rs_float <= PLATEAU_MAX_RESID_STD)

    return {
        "status": "OK",
        "n_raw": n_raw,
        "n_stage1": n1,
        "n_final": n2,
        "k": float(k),
        "b": float(b),
        "resid_std": resid_std_val,
        "inlier_fraction": inlier_frac,
        "x_span_final": x_span,
        "resid_trace": trace,
    }


def _round_floats_for_log(obj, ndigits: int):
    """Рекурсивно округляет float для компактного текстового лога (без изменения исходного trace)."""
    if obj is None:
        return None
    if isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if not np.isfinite(x):
            return x
        return round(x, ndigits)
    if isinstance(obj, dict):
        return {k: _round_floats_for_log(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_round_floats_for_log(v, ndigits) for v in obj]
        return t if isinstance(obj, list) else tuple(t)
    return obj


def _log_frame_resid_std(video_name: str, frame_idx: int, analysis: dict) -> None:
    """resid_std → cv_pipeline_log: по умолчанию одна строка (compact); verbose — построчно."""
    geom = analysis.get("geom") or {}
    rt = geom.get("resid_trace")
    nd = _cfg.log_pipeline_float_decimals
    pfx = f"[{video_name}] frame_idx={frame_idx} resid_std_diag"
    rs = geom.get("resid_std")
    if rs is not None and np.isfinite(rs):
        rs_show = f"{float(rs):.{nd}f}"
    else:
        rs_show = str(rs)

    if not rt:
        pipeline_log(
            f"{pfx}: laser_detected={analysis.get('laser_detected')} mask_pixels={analysis.get('mask_pixels')} "
            f"geom_status={geom.get('status')!r} resid_std={rs_show} resid_trace=missing"
        )
        return

    rt_rounded = _round_floats_for_log(rt, nd)
    js = json.dumps(rt_rounded, ensure_ascii=False, default=str)

    if not _cfg.log_resid_std_verbose:
        pipeline_log(
            f"{pfx} compact: laser_detected={analysis.get('laser_detected')} mask_pixels={analysis.get('mask_pixels')} "
            f"geom_status={geom.get('status')!r} resid_std={rs_show} resid_trace_json={js}"
        )
        return

    pipeline_log(
        f"{pfx}: laser_detected={analysis.get('laser_detected')} mask_pixels={analysis.get('mask_pixels')} "
        f"geom_status={geom.get('status')!r} resid_std={rs_show}"
    )

    def _line(key: str, val) -> None:
        pipeline_log(f"{pfx}: {key}={val}")

    ex = rt_rounded.get("exit")
    _line("trace_exit", ex)
    _line("n_raw", rt_rounded.get("n_raw"))
    _line("min_points_for_fit", rt_rounded.get("min_points_for_fit"))
    if ex == "NO_POINTS":
        return
    if ex == "TOO_FEW_STAGE1":
        _line("stage1_median_y", rt_rounded.get("stage1_median_y"))
        _line("stage1_mad_y", rt_rounded.get("stage1_mad_y"))
        _line("stage1_thr_y", rt_rounded.get("stage1_thr_y"))
        _line("n_stage1", rt_rounded.get("n_stage1"))
        _line("n_dropped_y_filter", rt_rounded.get("n_dropped_y_filter"))
        return

    _line("stage1_median_y", rt_rounded.get("stage1_median_y"))
    _line("stage1_mad_y", rt_rounded.get("stage1_mad_y"))
    _line("stage1_thr_y", rt_rounded.get("stage1_thr_y"))
    _line("n_stage1", rt_rounded.get("n_stage1"))
    _line("n_dropped_y_filter", rt_rounded.get("n_dropped_y_filter"))
    _line("stage1a_k_pre", rt_rounded.get("stage1a_k_pre"))
    _line("stage1a_b_pre", rt_rounded.get("stage1a_b_pre"))
    _line("stage1a_resid_median", rt_rounded.get("stage1a_resid_median"))
    _line("stage1a_resid_mad", rt_rounded.get("stage1a_resid_mad"))
    _line("stage1a_thr_r", rt_rounded.get("stage1a_thr_r"))
    _line(
        "stage1a_resid_min_max",
        f"{rt_rounded.get('stage1a_resid_min')}..{rt_rounded.get('stage1a_resid_max')}",
    )
    _line("stage1a_resid_std_pop_ddof0", rt_rounded.get("stage1a_resid_std_pop_ddof0"))
    _line("n_after_robust_mask", rt_rounded.get("n_after_robust_mask"))
    _line("n_dropped_resid_mask", rt_rounded.get("n_dropped_resid_mask"))
    _line("inlier_frac_vs_n_raw", rt_rounded.get("inlier_frac_vs_n_raw"))

    if ex == "TOO_FEW_FINAL":
        return

    _line("final_k", rt_rounded.get("final_k"))
    _line("final_b", rt_rounded.get("final_b"))
    _line("n_final", rt_rounded.get("n_final"))
    _line("resid2_n", rt_rounded.get("resid2_n"))
    _line(
        "resid2_min_max_mean",
        f"{rt_rounded.get('resid2_min')}/{rt_rounded.get('resid2_max')}/{rt_rounded.get('resid2_mean')}",
    )
    _line("resid2_median", rt_rounded.get("resid2_median"))
    _line("resid2_std_pop_ddof0", rt_rounded.get("resid2_std_pop_ddof0"))
    _line("resid_std_reported", rt_rounded.get("resid_std_reported"))
    _line("resid_std_formula", rt.get("resid_std_formula"))
    _line("resid_std_safe_std_matches_np", rt_rounded.get("resid_std_safe_std_matches_np"))
    _line("resid2_median_abs_dev", rt_rounded.get("resid2_median_abs_dev"))
    _line("xs_final_min_max", f"{rt_rounded.get('xs_final_min')}..{rt_rounded.get('xs_final_max')}")
    _line("x_span_final", rt_rounded.get("x_span_final"))
    _line("plateau_gate_resid_std_max", rt_rounded.get("plateau_gate_resid_std_max"))
    _line("plateau_resid_pass", rt_rounded.get("plateau_resid_pass"))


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
    return float(
        2.0 * width_score
        + 5.0 * area_score
        + 25.0 * min(aspect, 20.0)
        - 40.0 * dist_to_center
        - 2.0 * height_penalty
    )


def plateau_candidate_breakdown(analysis: dict) -> dict:
    """
    Пошаговая оценка кадра для plateau: значения метрик, пороги, pass/fail.
    Используется в логах и в frame_is_plateau_candidate.
    """
    checks = []
    first_fail = None

    def chk(name: str, passed: bool, value, limit, note: str = "") -> bool:
        checks.append(
            {
                "name": name,
                "pass": passed,
                "value": value,
                "limit": limit,
                "note": note,
            }
        )
        nonlocal first_fail
        if not passed and first_fail is None:
            first_fail = name
        return passed

    if not analysis.get("laser_detected"):
        chk("laser_detected", False, False, True, "нужен детект лазера (mask >= min_mask_pixels)")
        return {"ok": False, "checks": checks, "first_fail": first_fail or "laser_detected"}

    y = analysis.get("y_weighted_exg")
    y_fin = np.isfinite(y)
    chk("y_weighted_exg_finite", y_fin, float(y) if y_fin else None, None, "конечное y по ExG в ROI")
    if not y_fin:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    mp = int(analysis.get("mask_pixels", 0))
    chk("mask_pixels", mp >= _cfg.min_mask_pixels, mp, _cfg.min_mask_pixels, f">= min_mask_pixels ({_cfg.min_mask_pixels})")
    if mp < _cfg.min_mask_pixels:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    bp = analysis.get("band_px")
    bp_fin = np.isfinite(bp)
    band_ok = (not bp_fin) or (float(bp) <= PLATEAU_MAX_BAND_PX)
    chk(
        "band_px",
        band_ok,
        float(bp) if bp_fin else None,
        PLATEAU_MAX_BAND_PX,
        f"<= PLATEAU_MAX_BAND_PX ({PLATEAU_MAX_BAND_PX})",
    )
    if not band_ok:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    comp = analysis.get("laser_component")
    ch = float(comp["h"]) if comp is not None else None
    h_ok = comp is None or ch <= PLATEAU_MAX_COMPONENT_HEIGHT
    chk(
        "component_h",
        h_ok,
        ch,
        PLATEAU_MAX_COMPONENT_HEIGHT,
        f"<= PLATEAU_MAX_COMPONENT_HEIGHT ({PLATEAU_MAX_COMPONENT_HEIGHT})",
    )
    if not h_ok:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    geom = analysis.get("geom") or {}
    g_st = geom.get("status")
    g_ok = g_st == "OK"
    chk("geom_status", g_ok, g_st, "OK", "robust_line_from_points")
    if not g_ok:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    rs = geom.get("resid_std")
    rs_fin = np.isfinite(rs)
    rs_ok = (not rs_fin) or (float(rs) <= PLATEAU_MAX_RESID_STD)
    chk(
        "resid_std",
        rs_ok,
        float(rs) if rs_fin else None,
        PLATEAU_MAX_RESID_STD,
        f"<= PLATEAU_MAX_RESID_STD ({PLATEAU_MAX_RESID_STD})",
    )
    if not rs_ok:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    inf = geom.get("inlier_fraction")
    inf_fin = np.isfinite(inf)
    inf_ok = (not inf_fin) or (float(inf) >= PLATEAU_MIN_INLIER_FRACTION)
    chk(
        "inlier_fraction",
        inf_ok,
        float(inf) if inf_fin else None,
        PLATEAU_MIN_INLIER_FRACTION,
        f">= PLATEAU_MIN_INLIER_FRACTION ({PLATEAU_MIN_INLIER_FRACTION})",
    )
    if not inf_ok:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    xsp = geom.get("x_span_final")
    xsp_fin = np.isfinite(xsp)
    xsp_ok = (not xsp_fin) or (float(xsp) >= LINE_QUALITY_MIN_X_SPAN_PX)
    chk(
        "x_span_final",
        xsp_ok,
        float(xsp) if xsp_fin else None,
        LINE_QUALITY_MIN_X_SPAN_PX,
        f">= LINE_QUALITY_MIN_X_SPAN_PX ({LINE_QUALITY_MIN_X_SPAN_PX})",
    )
    if not xsp_ok:
        return {"ok": False, "checks": checks, "first_fail": first_fail}

    return {"ok": True, "checks": checks, "first_fail": None}


def frame_is_plateau_candidate(analysis):
    return bool(plateau_candidate_breakdown(analysis)["ok"])


def _plateau_failure_histogram(event_frames):
    """Сколько кадров серии прошли plateau и по какому первому отказу отсеклись остальные."""
    from collections import Counter

    c = Counter()
    for f in event_frames:
        bd = plateau_candidate_breakdown(f["analysis"])
        if bd["ok"]:
            c["plateau_ok"] += 1
        else:
            c[bd.get("first_fail") or "unknown"] += 1
    return dict(c)


def _log_event_plateau_diagnostics(
    video_name: str,
    event_id: int,
    event_frames,
    good_frames,
    plateau_reason: str,
    plateau_meta: dict,
    rep,
):
    """Дополняет cv_pipeline_log.txt: гистограмма отказов, разбор реп.-кадра, консенсус."""
    if not event_frames:
        return
    hist = _plateau_failure_histogram(event_frames)
    hist_s = ", ".join(f"{k}={v}" for k, v in sorted(hist.items(), key=lambda x: (-x[1], x[0])))
    pipeline_log(
        f"[{video_name}] ev{event_id} сводка plateau по кадрам серии "
        f"(всего {len(event_frames)}, good {len(good_frames)}): распределение первого отказа: {hist_s}"
    )
    rep_bd_ok = None
    if rep is not None:
        bd = plateau_candidate_breakdown(rep["analysis"])
        rep_bd_ok = bool(bd["ok"])
        fi = int(rep.get("frame_idx", -1))
        lines = [
            f"[{video_name}] ev{event_id} репрезентативный кадр frame_idx={fi}, "
            f"plateau={'да' if bd['ok'] else 'нет'}, first_fail={bd.get('first_fail')!r}:"
        ]
        for c in bd["checks"]:
            sym = "OK" if c["pass"] else "FAIL"
            lim = c["limit"]
            note = c.get("note") or ""
            if lim is None:
                lines.append(f"    {c['name']}: {sym} value={c['value']} {note}".rstrip())
            else:
                lines.append(
                    f"    {c['name']}: {sym} value={c['value']} порог={lim} {note}".rstrip()
                )
        for line in lines:
            pipeline_log(line)

    cm = plateau_meta.get("consensus") if plateau_meta else None
    if plateau_reason == "TOO_FEW_GOOD_FRAMES":
        pipeline_log(
            f"[{video_name}] ev{event_id} консенсус: не считался — "
            f"good-кадров {len(good_frames)} < min_good_frames {_cfg.min_good_frames}"
        )
    elif cm is not None:
        pipeline_log(
            f"[{video_name}] ev{event_id} консенсус: outcome={cm.get('outcome')}, "
            f"n_good_input={cm.get('n_good_input')}, "
            f"best_window_size={cm.get('best_window_size')}, "
            f"best_y_span={cm.get('best_y_span')}, "
            f"y_min={cm.get('y_at_min')}, y_max={cm.get('y_at_max')}, "
            f"лимит разброса Y≤{cm.get('y_consensus_span_max')} px, "
            f"нужно кадров≥{cm.get('min_good_frames')}, "
            f"reject={cm.get('reject_reason')!r}"
        )
    pipeline_event(
        {
            "stage": "event_plateau_diagnostics",
            "file": video_name,
            "event_id": event_id,
            "n_event_frames": len(event_frames),
            "n_good_frames": len(good_frames),
            "plateau_reason": plateau_reason,
            "first_fail_histogram": hist,
            "consensus_meta": cm,
            "rep_frame_idx": int(rep["frame_idx"]) if rep is not None else None,
            "rep_plateau_ok": rep_bd_ok,
        }
    )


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
    """Возвращает (список кадров консенсуса, метаданные для лога)."""
    meta = {
        "n_good_input": len(good_frames),
        "min_good_frames": _cfg.min_good_frames,
        "y_consensus_span_max": Y_CONSENSUS_SPAN,
        "outcome": "empty",
        "best_window_size": 0,
        "best_y_span": None,
        "y_at_min": None,
        "y_at_max": None,
        "reject_reason": None,
    }
    if len(good_frames) < _cfg.min_good_frames:
        meta["outcome"] = "too_few_good_for_consensus"
        meta["reject_reason"] = f"good кадров {len(good_frames)} < min_good_frames {_cfg.min_good_frames}"
        return [], meta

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
        meta["outcome"] = "no_window"
        meta["reject_reason"] = "best_r < best_l"
        return [], meta

    span = ys[best_r] - ys[best_l]
    size = best_r - best_l + 1
    meta["best_window_size"] = int(size)
    meta["best_y_span"] = float(span)
    meta["y_at_min"] = float(ys[best_l])
    meta["y_at_max"] = float(ys[best_r])

    if size < _cfg.min_good_frames or span > Y_CONSENSUS_SPAN:
        meta["outcome"] = "best_window_fails_thresholds"
        if size < _cfg.min_good_frames:
            meta["reject_reason"] = (
                f"размер окна {size} < min_good_frames {_cfg.min_good_frames}"
            )
        else:
            meta["reject_reason"] = (
                f"разброс Y по окну {span:.3f} > Y_CONSENSUS_SPAN {Y_CONSENSUS_SPAN}"
            )
        return [], meta

    idx_set = {ordered[k][0] for k in range(best_l, best_r + 1)}
    consensus = [good_frames[i] for i in range(len(good_frames)) if i in idx_set]
    meta["outcome"] = "ok"
    meta["consensus_n"] = len(consensus)
    meta["reject_reason"] = None
    return consensus, meta


def select_measurement_frames(event_frames):
    if not event_frames:
        return [], [], "NO_EVENT", {"n_event_frames": 0}

    good_frames = [f for f in event_frames if frame_is_plateau_candidate(f["analysis"])]
    base = {"n_event_frames": len(event_frames), "n_good": len(good_frames)}

    if len(good_frames) < _cfg.min_good_frames:
        return good_frames, [], "TOO_FEW_GOOD_FRAMES", base

    consensus_group, cons_meta = find_consensus_group(good_frames)
    base["consensus"] = cons_meta
    if len(consensus_group) < _cfg.min_good_frames:
        if len(good_frames) >= _cfg.min_good_frames:
            return good_frames, good_frames, "FALLBACK_GOOD_FRAMES", base
        return good_frames, [], "NO_CONSENSUS_GROUP", base

    return good_frames, consensus_group, "OK", base


# -----------------------------------------------------------------------------
# АНАЛИЗ КАДРА
# -----------------------------------------------------------------------------

_early_reject_count = 0
_shape_reject_count = 0


def _empty_geom():
    return robust_line_from_points(
        np.array([], dtype=np.float32),
        np.array([], dtype=np.float32),
        None,
    )


def _make_empty_analysis(h, w, x0, x1, roi_y0, roi_y1, roi_w, roi, mask):
    empty = np.zeros_like(mask)
    analysis = {
        "frame_h": h, "frame_w": w,
        "roi_x0": x0, "roi_x1": x1, "roi_y0": roi_y0, "roi_y1": roi_y1,
        "roi_w": roi_w, "roi": roi,
        "mask": empty, "full_mask": mask,
        "components": [], "laser_component": None,
        "laser_detected": False, "mask_pixels": 0,
        "y_weighted_exg": np.nan, "y_mask_median": np.nan,
        "band_px": np.nan, "slope_dy_dx": np.nan,
        "bbox": (np.nan, np.nan, np.nan, np.nan),
        "geom": _empty_geom(),
        "mask_rule_mode": _MASK_META.get("mode", "emergency"),
        "mask_rule_short": _MASK_META.get("short", ""),
    }
    analysis["plateau_candidate"] = False
    return analysis


def analyze_frame(frame_bgr, timing: Optional[TimingStats] = None):
    global _early_reject_count, _shape_reject_count
    h, w = frame_bgr.shape[:2]
    roi_w = max(1, int(w * _cfg.center_roi_frac))
    x0 = (w - roi_w) // 2
    x1 = x0 + roi_w
    roi_y0 = int(np.clip(round(h * _cfg.roi_y_start_frac), 0, h - 1))
    roi_y1 = int(np.clip(round(h * _cfg.roi_y_end_frac), roi_y0 + 1, h))

    roi = frame_bgr[roi_y0:roi_y1, x0:x1]
    with time_scope(timing, "af.mask_channels"):
        mask, r, g, b, exg, intensity = build_mask_and_channels(roi)

    mask_nz = int(np.count_nonzero(mask))
    if mask_nz < _cfg.min_mask_pixels:
        _early_reject_count += 1
        if _early_reject_count <= 5 or _early_reject_count % 500 == 0:
            pipeline_log(
                f"[early_reject] mask_nonzero={mask_nz} < min_mask_pixels={_cfg.min_mask_pixels}"
                f" (total: {_early_reject_count})"
            )
        return _make_empty_analysis(h, w, x0, x1, roi_y0, roi_y1, roi_w, roi, mask)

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

        for comp in components:
            comp["score"] = component_score(comp, roi_w)

        laser_component = max(components, key=lambda c: c["score"]) if components else None
        if laser_component is not None:
            lc_aspect = laser_component["w"] / max(1, laser_component["h"])
            lc_area = laser_component["area"]
            if lc_aspect < _cfg.min_laser_aspect_ratio or lc_area < _cfg.min_laser_area:
                _shape_reject_count += 1
                if _shape_reject_count <= 10 or _shape_reject_count % 500 == 0:
                    pipeline_log(
                        f"[shape_reject] area={lc_area} w={laser_component['w']} "
                        f"h={laser_component['h']} aspect={lc_aspect:.1f}"
                        f" (need aspect>={_cfg.min_laser_aspect_ratio} area>={_cfg.min_laser_area})"
                        f" (total: {_shape_reject_count})"
                    )
                laser_component = None

        selected_mask = np.zeros_like(mask)
        if laser_component is not None:
            selected_mask[labels == laser_component["id"]] = 255

    ys, xs = np.where(selected_mask > 0)
    mask_pixels = int(len(xs))
    laser_detected = mask_pixels >= _cfg.min_mask_pixels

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

    with time_scope(timing, "af.robust_line"):
        if mask_pixels > 0:
            lx, ly = collapse_laser_mask_to_column_centers(xs, ys, exg, exg_weighted=True)
            geom = robust_line_from_points(lx, ly, None)
        else:
            geom = robust_line_from_points(
                np.array([], dtype=np.float32),
                np.array([], dtype=np.float32),
                None,
            )

    analysis = {
        "frame_h": h,
        "frame_w": w,
        "roi_x0": x0,
        "roi_x1": x1,
        "roi_y0": roi_y0,
        "roi_y1": roi_y1,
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
        "band_px": band_px,
        "slope_dy_dx": slope_dy_dx,
        "bbox": bbox,
        "geom": geom,
        "mask_rule_mode": _MASK_META.get("mode", "emergency"),
        "mask_rule_short": _MASK_META.get("short", ""),
    }
    analysis["plateau_candidate"] = frame_is_plateau_candidate(analysis)
    return analysis


def draw_debug_overlay(frame_bgr, analysis, event_label, status_short, measure_window=None):
    frame = frame_bgr.copy()
    x0 = int(analysis["roi_x0"])
    x1 = int(analysis["roi_x1"])
    roi_y0 = int(analysis.get("roi_y0", 0))
    roi_y1 = int(analysis.get("roi_y1", frame.shape[0]))
    roi = frame[roi_y0:roi_y1, x0:x1]

    full_mask = analysis.get("full_mask", analysis["mask"])
    components = analysis.get("components", [])
    laser_component = analysis.get("laser_component")

    cv2.rectangle(frame, (x0, roi_y0), (x1, roi_y1 - 1), (255, 0, 0), 2)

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

    y_mask_median = analysis.get("y_mask_median", np.nan)
    if np.isfinite(y_mask_median):
        cx = roi.shape[1] // 2
        cy = int(round(y_mask_median))
        cv2.circle(roi, (cx, cy), 6, (0, 255, 255), -1)

    mmode = analysis.get("mask_rule_mode")
    mshort = analysis.get("mask_rule_short")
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
    if mshort:
        lines.insert(2, f"mask_rule={mmode or '?'}: {mshort}")
    if measure_window is not None:
        lines.append(f"measure_window={measure_window}")

    y_txt = 28
    for line in lines:
        cv2.putText(frame, line, (20, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (20, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 1, cv2.LINE_AA)
        y_txt += 28

    fh = int(frame.shape[0])
    if str(status_short).strip().upper() == "OK" and analysis.get("laser_detected"):
        banner = "LASER LOCKED"
        bx, by = 20, fh - 36
        cv2.putText(
            frame, banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 6, cv2.LINE_AA
        )
        cv2.putText(
            frame, banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (80, 255, 120), 2, cv2.LINE_AA
        )

    return frame


def build_mask_preview(frame_bgr, analysis):
    frame = frame_bgr.copy()
    x0 = int(analysis["roi_x0"])
    x1 = int(analysis["roi_x1"])
    roi_y0 = int(analysis.get("roi_y0", 0))
    roi_y1 = int(analysis.get("roi_y1", frame.shape[0]))
    roi = frame[roi_y0:roi_y1, x0:x1]
    mask = analysis["mask"]

    red = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    red[:, :, 2] = mask
    roi[:] = cv2.addWeighted(roi, 0.65, red, 0.55, 0)
    cv2.rectangle(frame, (x0, roi_y0), (x1, roi_y1 - 1), (255, 0, 0), 2)
    return frame


# -----------------------------------------------------------------------------
# СОБЫТИЯ
# -----------------------------------------------------------------------------

def finalize_status(metrics):
    reasons = []

    if not np.isfinite(metrics["y_weighted_exg"]):
        reasons.append("NO_Y")
    if not np.isfinite(metrics["mask_pixels"]) or metrics["mask_pixels"] < float(_cfg.min_mask_pixels):
        reasons.append("LOW_MASK")
    if np.isfinite(metrics["band_px"]) and metrics["band_px"] > STATUS_MAX_BAND_MEAN:
        reasons.append("WIDE_BAND")
    if np.isfinite(metrics["laser_y_std_px"]) and metrics["laser_y_std_px"] > STATUS_MAX_Y_STD:
        reasons.append("UNSTABLE_Y")
    if np.isfinite(metrics["exg_resid_std"]) and metrics["exg_resid_std"] > STATUS_MAX_RESID_STD:
        reasons.append("NOISY_LINE")
    if np.isfinite(metrics["exg_inlier_fraction"]) and metrics["exg_inlier_fraction"] < STATUS_MIN_INLIER_FRACTION:
        reasons.append("LOW_INLIERS")
    if np.isfinite(metrics["exg_x_span_final"]) and metrics["exg_x_span_final"] < LINE_QUALITY_MIN_X_SPAN_PX:
        reasons.append("SHORT_LINE")
    if int(metrics["stable_frames"]) < _cfg.min_good_frames:
        reasons.append("TOO_FEW_GOOD_FRAMES")
    if int(metrics["measure_frames"]) < _cfg.min_good_frames:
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


def video_files_from_payload(payload: dict) -> List[Path]:
    """
    Список файлов для анализа: из payload['inputs'] (абсолютные пути из Tauri),
    иначе — все подходящие файлы в ./videos (запуск вручную).
    """
    raw = payload.get("inputs")
    if isinstance(raw, list) and raw:
        out: List[Path] = []
        allowed_exts = VIDEO_EXTS | IMAGE_EXTS
        for p in raw:
            if not isinstance(p, str) or not p.strip():
                continue
            path = Path(p)
            if path.is_file() and path.suffix.lower() in allowed_exts:
                out.append(path)
        if out:
            return out
    return iter_video_files(Path(VIDEO_DIR))


def process_video(
    video_path: Path,
    writer,
    manifest_frames,
    calibration_reports: list,
    *,
    marker_size_mm: float = EMERGENCY_FALLBACK_MARKER_SIZE_MM,
    gap_mm: float = EMERGENCY_FALLBACK_GAP_MM,
    aruco_dict_name: str = EMERGENCY_FALLBACK_ARUCO_DICT_NAME,
    expected_markers: int = EMERGENCY_FALLBACK_EXPECTED_MARKERS,
    initial_calibration_frame_count: int = DEFAULT_INITIAL_CALIBRATION_FRAMES,
    max_mean_abs_error_center_distance_mm: float = DEFAULT_MAX_MEAN_ABS_ERROR_CENTER_DISTANCE_MM,
    floor_height_coeffs=None,
    timing_stats: Optional[TimingStats] = None,
    debug_scan_manifest_rows: Optional[list] = None,
    cv_ui_run_id: str = "",
):
    global _early_reject_count, _shape_reject_count
    _early_reject_count = 0
    _shape_reject_count = 0
    timing = TimingStats()
    is_image_input = video_path.suffix.lower() in IMAGE_EXTS
    tmp_video_path = None
    min_event_frames_required = 1 if is_image_input else _cfg.min_event_frames
    if is_image_input:
        with time_scope(timing, "pv.image_to_temp_video"):
            frame = load_image_frame_with_orientation(video_path)
            if frame is not None:
                tmp_video = video_path.with_suffix(".tmp_frame.mp4")
                tmp_video_path = tmp_video
                writer_tmp = open_cv_video_writer_mp4_for_webview(
                    tmp_video, 30.0, (frame.shape[1], frame.shape[0])
                )
                if writer_tmp is not None and writer_tmp.isOpened():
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
    pipeline_log(
        f"[{video_path.name}] filter config: core_g_margin={_cfg.core_g_margin}, "
        f"min_laser_aspect={_cfg.min_laser_aspect_ratio}, "
        f"min_laser_area={_cfg.min_laser_area}, "
        f"min_mask_pixels={_cfg.min_mask_pixels}, "
        f"exg_threshold={_cfg.exg_threshold}, min_g={_cfg.min_g}"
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
            good_frames, measure_frames, plateau_reason, plateau_meta = select_measurement_frames(event_frames)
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
            _log_event_plateau_diagnostics(
                video_path.name,
                event_idx,
                event_frames,
                good_frames,
                plateau_reason,
                plateau_meta,
                rep,
            )

            ys = [f["analysis"]["y_weighted_exg"] for f in source_frames if np.isfinite(f["analysis"]["y_weighted_exg"])]
            y_masks = [f["analysis"]["y_mask_median"] for f in source_frames if np.isfinite(f["analysis"]["y_mask_median"])]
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
                "y_mask_median": safe_median(y_masks),
                "band_px": safe_mean(bands),
                "slope_dy_dx": safe_mean(slopes),
                "mask_pixels": safe_mean(masks),
                "exg_resid_std": safe_mean(resids),
                "exg_inlier_fraction": safe_mean(inliers),
                "exg_x_span_final": safe_mean(xspans),
                "laser_y_std_px": safe_std(ys),
            }

            status, fail_reason = finalize_status(metrics)
            if plateau_reason != "OK":
                fail_reason = f"{fail_reason};{plateau_reason}" if fail_reason else plateau_reason
                if len(source_frames) < _cfg.min_good_frames:
                    status = "BAD"
            metrics["status"] = status
            metrics["fail_reason"] = fail_reason

        debug_name_base = f"{numeric_id}_ev{event_idx:03d}_{'ok' if status == 'OK' else 'bad'}"
        raw_frame_path = DEBUG_FRAMES_DIR / f"{debug_name_base}_frame_raw.png"
        debug_frame_path = DEBUG_FRAMES_DIR / f"{debug_name_base}_frame_debug.png"
        debug_mask_path = DEBUG_MASKS_DIR / f"{debug_name_base}_frame_mask.png"

        save_png_pair = (status == "OK" and _cfg.save_debug_png_ok) or (status == "BAD" and _cfg.save_debug_png_bad)
        measure_window = None
        if source_frames:
            measure_window = f"{source_frames[0]['frame_idx']}..{source_frames[-1]['frame_idx']}"
        overlay = None
        mask_preview = None
        mask_written = False
        if save_png_pair:
            with time_scope(timing, "evt.imwrite_raw"):
                cv2.imwrite(str(raw_frame_path), rep["frame"])
            with time_scope(timing, "evt.draw_debug_overlay"):
                overlay = draw_debug_overlay(rep["frame"], rep["analysis"], event_idx, status, measure_window=measure_window)
            with time_scope(timing, "evt.build_mask_preview"):
                mask_preview = build_mask_preview(rep["frame"], rep["analysis"])
            with time_scope(timing, "evt.imwrite_debug_png"):
                cv2.imwrite(str(debug_frame_path), overlay)
                if _cfg.save_debug_mask:
                    cv2.imwrite(str(debug_mask_path), mask_preview)
                    mask_written = True
        elif _cfg.save_debug_mask:
            with time_scope(timing, "evt.build_mask_preview"):
                mask_preview = build_mask_preview(rep["frame"], rep["analysis"])
            with time_scope(timing, "evt.imwrite_debug_png"):
                cv2.imwrite(str(debug_mask_path), mask_preview)
                mask_written = True

        with time_scope(timing, "evt.metrics_world_manifest"):
            roi_x0 = int(rep["analysis"]["roi_x0"])
            roi_x1 = int(rep["analysis"]["roi_x1"])
            roi_y0 = int(rep["analysis"]["roi_y0"])
            roi_y1 = int(rep["analysis"]["roi_y1"])
            y_wr_roi = metrics["y_weighted_exg"]
            y_weighted_exg = (
                finite_or_none(float(roi_y0) + float(y_wr_roi)) if np.isfinite(y_wr_roi) else None
            )
            
            k = finite_or_none(rep["analysis"]["geom"].get("k"))
            b = finite_or_none(rep["analysis"]["geom"].get("b"))
            bbox = rep["analysis"]["bbox"]
            bbox_x0 = finite_or_none(bbox[0] + roi_x0) if np.isfinite(bbox[0]) else None
            bbox_y0 = finite_or_none(bbox[1] + roi_y0) if np.isfinite(bbox[1]) else None
            bbox_x1 = finite_or_none(bbox[2] + roi_x0) if np.isfinite(bbox[2]) else None
            bbox_y1 = finite_or_none(bbox[3] + roi_y0) if np.isfinite(bbox[3]) else None

            metrics["label"] = debug_name_base
            metrics["raw_frame_path"] = str(raw_frame_path).replace("\\", "/") if save_png_pair else ""
            metrics["debug_frame_path"] = str(debug_frame_path).replace("\\", "/") if save_png_pair else ""
            metrics["debug_mask_path"] = str(debug_mask_path).replace("\\", "/") if mask_written else ""
            metrics["roi_x0"] = roi_x0
            metrics["roi_x1"] = roi_x1
            metrics["roi_y0"] = roi_y0
            metrics["roi_y1"] = roi_y1
            metrics["y_weighted_exg"] = y_weighted_exg
            ym = metrics["y_mask_median"]
            y_mask_median = finite_or_none(float(roi_y0) + float(ym)) if np.isfinite(ym) else None
            metrics["y_mask_median"] = y_mask_median
            metrics["line_k"] = k
            metrics["line_b"] = b
            line_center_x = None
            line_center_y = None
            if k is not None and b is not None:
                x_center = 0.5 * (float(roi_x0) + float(roi_x1))
                x_roi = x_center - float(roi_x0)
                y_roi = float(k) * x_roi + float(b)
                line_center_x = finite_or_none(x_center)
                line_center_y = finite_or_none(float(roi_y0) + y_roi)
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
            metrics["y_mask_median_floor_mm"] = finite_or_none(
                real_floor_height_mm(floor_height_coeffs, xc_roi, y_mask_median, h_i2w)
            )
            metrics["line_center_floor_mm"] = finite_or_none(
                real_floor_height_mm(floor_height_coeffs, line_center_x, line_center_y, h_i2w)
            )

            metrics["bbox_x0"] = bbox_x0
            metrics["bbox_y0"] = bbox_y0
            metrics["bbox_x1"] = bbox_x1
            metrics["bbox_y1"] = bbox_y1
            event_metrics_rows.append(metrics)

            png_note = "PNG сохранены (raw/debug/mask)" if save_png_pair else "PNG не писались (saveDebugPng*)"
            pipeline_log(
                f"[{video_path.name}] событие ev{event_idx} ({debug_name_base}): status={status} "
                f"frames {metrics['start_frame']}..{metrics['end_frame']}, plateau={plateau_reason}, "
                f"measure_frames={len(source_frames)}, stable={len(good_frames)} → {png_note}"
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

            point_coords = {
                "weightedExg": {
                    "pixel": {
                        "x": finite_or_none((float(roi_x0) + float(roi_x1)) / 2.0),
                        "y": finite_or_none(y_weighted_exg),
                    },
                    "worldMm": (
                        (
                            lambda w: {
                                "x": finite_or_none(w[0]),
                                "y": finite_or_none(w[1]),
                            }
                        )(
                            image_point_xy_to_world_mm(
                                (float(roi_x0) + float(roi_x1)) / 2.0,
                                float(y_weighted_exg),
                                h_i2w,
                            )
                        )
                        if (h_i2w is not None and y_weighted_exg is not None and np.isfinite(float(y_weighted_exg)))
                        else {"x": None, "y": None}
                    ),
                    "floorMm": finite_or_none(metrics["y_weighted_exg_floor_mm"]),
                },
                "maskMedian": {
                    "pixel": {
                        "x": finite_or_none((float(roi_x0) + float(roi_x1)) / 2.0),
                        "y": finite_or_none(y_mask_median),
                    },
                    "worldMm": (
                        (
                            lambda w: {
                                "x": finite_or_none(w[0]),
                                "y": finite_or_none(w[1]),
                            }
                        )(
                            image_point_xy_to_world_mm(
                                (float(roi_x0) + float(roi_x1)) / 2.0,
                                float(y_mask_median),
                                h_i2w,
                            )
                        )
                        if (h_i2w is not None and y_mask_median is not None and np.isfinite(float(y_mask_median)))
                        else {"x": None, "y": None}
                    ),
                    "floorMm": finite_or_none(metrics["y_mask_median_floor_mm"]),
                },
                # Keep "lineCenter" naming as requested.
                "lineCenter": {
                    "pixel": {
                        "x": finite_or_none(line_center_x),
                        "y": finite_or_none(line_center_y),
                    },
                    "worldMm": {
                        "x": finite_or_none(line_center_x_mm),
                        "y": finite_or_none(line_center_y_mm),
                    },
                    "floorMm": finite_or_none(metrics["line_center_floor_mm"]),
                },
            }

            manifest_frames.append(
                {
                    "eventId": f"ev{event_idx:03d}",
                    "status": "ok" if status == "OK" else "bad",
                    "videoFile": video_path.name,
                    "result": point_coords,
                    "tech": {
                        "line": {"k": k, "b": b},
                        "bbox": {"x0": bbox_x0, "y0": bbox_y0, "x1": bbox_x1, "y1": bbox_y1},
                        "frames": {"measure": int(len(source_frames)), "stable": int(len(good_frames))},
                        "quality": {"plateauReason": plateau_reason, "statusReason": fail_reason},
                        "artifacts": {
                            "rawFrame": metrics["raw_frame_path"],
                            "debugFrame": metrics["debug_frame_path"],
                            "mask": metrics["debug_mask_path"],
                        },
                        "roi": {"x0": roi_x0, "x1": roi_x1, "y0": roi_y0, "y1": roi_y1},
                        "timing": {
                            "startFrame": metrics["start_frame"],
                            "endFrame": metrics["end_frame"],
                            "startTimeS": metrics["start_time_s"],
                            "endTimeS": metrics["end_time_s"],
                        },
                        "fps": finite_or_none(fps),
                    },
                }
            )

    pipeline_log(
        f"[{video_path.name}] основной проход: FRAME_STRIDE={FRAME_STRIDE}, "
        f"max_gap_frames={_cfg.max_gap_frames}, fps={float(fps):.3f}"
    )

    fw = int(w_hint) if w_hint else 1920
    fh = int(h_hint) if h_hint else 1080
    debug_vw = None
    if _cfg.save_debug_video:
        debug_mp4 = DEBUG_DIR / f"{video_path.stem}_debug_scan.mp4"
        debug_vw = open_cv_video_writer_mp4_for_webview(debug_mp4, fps, (fw, fh))
        if debug_vw is None:
            pipeline_log(f"[{video_path.name}] не удалось открыть VideoWriter для отладочного видео")
        else:
            pipeline_log(f"[{video_path.name}] отладочное видео: {debug_mp4.name}")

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
            if cv_ui_run_id:
                emit_cv_ui_event(
                    cv_ui_run_id,
                    status="running",
                    stage="scanning",
                    message=f"{video_path.name}: кадров с диска ≈ {read_frames}",
                    progress={
                        "current": read_frames,
                        "total": int(n_frames_hint) if n_frames_hint and n_frames_hint > 0 else None,
                        "phase": "frames",
                    },
                )

        analysis = analyze_frame(frame, timing=timing)
        if _cfg.log_resid_std_per_frame:
            _log_frame_resid_std(video_path.name, frame_idx, analysis)
        laser_detected = analysis["laser_detected"]

        if debug_vw is not None:
            ov = draw_debug_overlay(frame, analysis, frame_idx, "scan", "—")
            debug_vw.write(ov)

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
                if gap_frames <= _cfg.max_gap_frames:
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

    if debug_vw is not None:
        debug_vw.release()

    if debug_scan_manifest_rows is not None and _cfg.save_debug_video:
        dbg_mp4 = DEBUG_DIR / f"{video_path.stem}_debug_scan.mp4"
        if dbg_mp4.is_file():
            try:
                rel = dbg_mp4.relative_to(Path.cwd())
            except ValueError:
                rel = dbg_mp4
            debug_scan_manifest_rows.append(
                {"videoFile": video_path.name, "path": str(rel).replace("\\", "/")}
            )

    pipeline_log(
        f"[{video_path.name}] filter stats: early_mask_rejects={_early_reject_count}, "
        f"shape_rejects={_shape_reject_count}"
    )
    cap.release()


def main():
    global _last_cv_ui_run_id
    open_pipeline_logging()
    _last_cv_ui_run_id = ""
    try:
        _main_inner()
    finally:
        close_pipeline_logging()


def _main_inner():
    global _last_cv_ui_run_id
    payload = read_stdin_payload()
    _last_cv_ui_run_id = str(payload.get("runId") or "").strip()
    apply_config_from_payload(payload)
    marker_size_mm = _payload_float(payload, "markerSizeMm", EMERGENCY_FALLBACK_MARKER_SIZE_MM)
    gap_mm = _payload_float(payload, "gapMm", EMERGENCY_FALLBACK_GAP_MM)
    aruco_dict_name = _payload_str(payload, "arucoDictName", EMERGENCY_FALLBACK_ARUCO_DICT_NAME)
    expected_markers = _payload_int(payload, "expectedMarkers", EMERGENCY_FALLBACK_EXPECTED_MARKERS)
    initial_calibration_frame_count = int(
        payload.get("initialCalibrationFrameCount", DEFAULT_INITIAL_CALIBRATION_FRAMES)
    )
    max_mean_abs_error_center_distance_mm = float(
        payload.get("maxMeanAbsErrorCenterDistanceMm", DEFAULT_MAX_MEAN_ABS_ERROR_CENTER_DISTANCE_MM)
    )

    _resid_log_mode = (
        "off"
        if not _cfg.log_resid_std_per_frame
        else ("verbose" if _cfg.log_resid_std_verbose else "compact")
    )
    pipeline_log(
        f"параметры: marker_mm={marker_size_mm} gap_mm={gap_mm} dict={aruco_dict_name} "
        f"expected_markers={expected_markers} initial_cal_frames={initial_calibration_frame_count} "
        f"max_mae_mm={max_mean_abs_error_center_distance_mm} | "
        f"ROI width%={_cfg.center_roi_frac * 100:.1f} Y%=[{_cfg.roi_y_start_frac * 100:.1f},{_cfg.roi_y_end_frac * 100:.1f}] "
        f"minG={_cfg.min_g} exg={_cfg.exg_threshold} minMaskPx={_cfg.min_mask_pixels} "
        f"event: gap={_cfg.max_gap_frames} minEv={_cfg.min_event_frames} minGood={_cfg.min_good_frames} "
        f"save png ok/bad/mask/video={_cfg.save_debug_png_ok}/{_cfg.save_debug_png_bad}/{_cfg.save_debug_mask}/{_cfg.save_debug_video} | "
        f"resid_std_log={_resid_log_mode} float_dec={_cfg.log_pipeline_float_decimals}"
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
            "roiCenterWidthPercent": round(_cfg.center_roi_frac * 100.0, 4),
            "roiYStartPercent": round(_cfg.roi_y_start_frac * 100.0, 4),
            "roiYEndPercent": round(_cfg.roi_y_end_frac * 100.0, 4),
            "minG": _cfg.min_g,
            "exgThreshold": _cfg.exg_threshold,
            "laserPixelRule": _cfg.laser_pixel_rule,
            "laserFallbackRule": _cfg.laser_fallback_rule,
            "minMaskPixels": _cfg.min_mask_pixels,
            "maxGapFrames": _cfg.max_gap_frames,
            "minEventFrames": _cfg.min_event_frames,
            "minGoodFrames": _cfg.min_good_frames,
            "saveDebugPngOk": _cfg.save_debug_png_ok,
            "saveDebugPngBad": _cfg.save_debug_png_bad,
            "saveDebugMask": _cfg.save_debug_mask,
            "saveDebugVideo": _cfg.save_debug_video,
            "logResidStdPerFrame": _cfg.log_resid_std_per_frame,
            "logResidStdVerbose": _cfg.log_resid_std_verbose,
            "logPipelineFloatDecimals": _cfg.log_pipeline_float_decimals,
        }
    )

    run_timing = TimingStats()
    with time_scope(run_timing, "main.load_floor_height"):
        floor_height_coeffs = load_floor_height_coeffs(marker_size_mm, gap_mm)
    pipeline_log(f"height_model / плоскость пола: {'OK' if floor_height_coeffs is not None else 'нет (coeffs=None)'}")

    video_files = video_files_from_payload(payload)
    if not video_files:
        raise FileNotFoundError(
            f"Нет файлов для анализа: проверьте payload['inputs'] или папку '{VIDEO_DIR}'"
        )

    pipeline_log(f"файлов к обработке: {len(video_files)} → {[p.name for p in video_files]}")
    pipeline_event({"stage": "video_list", "count": len(video_files), "files": [p.name for p in video_files]})
    emit_cv_ui_event(
        _last_cv_ui_run_id,
        status="running",
        stage="starting",
        message=f"К обработке файлов: {len(video_files)}",
        progress={"current": 0, "total": len(video_files), "phase": "videos"},
    )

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
        "line_center_y",
        "band_px",
        "slope_dy_dx",
        "mask_pixels",
        "exg_resid_std",
        "exg_inlier_fraction",
        "exg_x_span_final",
        "label",
        "raw_frame_path",
        "debug_frame_path",
        "debug_mask_path",
        "roi_x0",
        "roi_x1",
        "roi_y0",
        "roi_y1",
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
        "y_mask_median_floor_mm",
        "line_center_floor_mm",
        "bbox_x0",
        "bbox_y0",
        "bbox_x1",
        "bbox_y1",
    ]

    manifest_frames = []
    calibration_reports: list = []
    debug_scan_videos: list = []
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for vi, video_path in enumerate(video_files):
            emit_cv_ui_event(
                _last_cv_ui_run_id,
                status="running",
                stage="analyzing",
                message=f"Видео {vi + 1}/{len(video_files)}: {video_path.name}",
                progress={"current": vi, "total": len(video_files), "phase": "videos"},
            )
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
                debug_scan_manifest_rows=debug_scan_videos,
                cv_ui_run_id=_last_cv_ui_run_id,
            )
            emit_cv_ui_event(
                _last_cv_ui_run_id,
                status="running",
                stage="video_done",
                message=f"Готово: {video_path.name}",
                progress={"current": vi + 1, "total": len(video_files), "phase": "videos"},
            )
            print(f"Готово: {video_path.name}")

    with time_scope(run_timing, "main.write_manifest_and_homography_json"):
        emit_cv_ui_event(
            _last_cv_ui_run_id,
            status="running",
            stage="writing",
            message="Запись manifest и отчётов…",
            progress={"current": len(video_files), "total": len(video_files), "phase": "write"},
        )
        fps_values = {
            finite_or_none((ev.get("tech") or {}).get("fps"))
            for ev in manifest_frames
            if finite_or_none((ev.get("tech") or {}).get("fps")) is not None
        }
        fps_run = next(iter(fps_values)) if len(fps_values) == 1 else None

        first_cal = calibration_reports[0] if calibration_reports else {}
        first_roi = (((manifest_frames[0] if manifest_frames else {}).get("tech") or {}).get("roi")) or {}
        floor_plane = (
            {
                "a": float(floor_height_coeffs.a),
                "b": float(floor_height_coeffs.b),
                "c": float(floor_height_coeffs.c),
            }
            if floor_height_coeffs is not None
            else None
        )
        manifest_v2 = {
            "manifestVersion": "2.0",
            "videoFile": (video_files[0].name if len(video_files) == 1 else None),
            "runMeta": {
                "createdAt": _utc_now_iso8601(),
                "toolVersion": _resolve_tool_version(payload),
                "gitCommit": _detect_git_commit(),
                "frameStride": int(FRAME_STRIDE),
                "fps": fps_run,
                "videoCount": int(len(video_files)),
            },
            "calibration": {
                "ok": bool(first_cal.get("ok")),
                "failureReason": first_cal.get("failure_reason"),
                "frameIndex": first_cal.get("calibration_frame_index"),
                "maeMm": first_cal.get("mean_abs_error_center_distance_mm"),
                "homographyImageToWorld": first_cal.get("homography_image_to_world")
                if first_cal.get("ok")
                else None,
                "floorPlane": floor_plane,
                "roi": {
                    "x0": first_roi.get("x0"),
                    "x1": first_roi.get("x1"),
                    "y0": first_roi.get("y0"),
                    "y1": first_roi.get("y1"),
                },
            },
            "events": manifest_frames,
        }
        validate_manifest_v2_or_raise(manifest_v2)
        with open("analysis_manifest.json", "w", encoding="utf-8") as mf:
            json.dump(
                manifest_v2,
                mf,
                ensure_ascii=False,
                indent=2,
            )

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
