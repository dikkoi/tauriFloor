#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import sys
from pathlib import Path

import numpy as np

# Согласовано с floorviz-tauri/src/cvHistogramMetrics.js
DEFAULT_HISTOGRAM_METRICS = [
    "exg",
    "gmaxrb",
    "g",
    "local_contrast_g",
    "local_contrast_exg",
    "hue",
    "g_norm",
    "lab_a",
    "intensity",
    "grad_mag",
    "component_aspect_ratio",
    "fwhm_vertical_profile_g",
    "vertical_profile_g",
]

METRIC_TO_COLUMNS = {
    "exg": ("laser_exg_values", "bg_exg_values"),
    "gmaxrb": ("laser_gmaxrb_values", "bg_gmaxrb_values"),
    "g": ("laser_g_values", "bg_g_values"),
    "local_contrast_g": ("laser_local_contrast_g_values", "bg_local_contrast_g_values"),
    "local_contrast_exg": ("laser_local_contrast_exg_values", "bg_local_contrast_exg_values"),
    "hue": ("laser_hue_values", "bg_hue_values"),
    "g_norm": ("laser_gnorm_values", "bg_gnorm_values"),
    "lab_a": ("laser_laba_values", "bg_laba_values"),
    "intensity": ("laser_intensity_values", "bg_intensity_values"),
    "grad_mag": ("laser_gradmag_values", "bg_gradmag_values"),
}

ALLOWED_METRICS = frozenset(DEFAULT_HISTOGRAM_METRICS)

# Минимальная колонка для read_parquet, когда тяжёрые list-поля не нужны (N/A метрики).
_PARQUET_STUB_COLUMN = "frame_id"


def parquet_columns_for_metric(metric: str) -> list[str]:
    """Имена колонок Parquet, нужные для гистограммы по метрике. Пусто — только scalar N/A."""
    m = str(metric or "").strip().lower()
    if m in ("component_aspect_ratio", "fwhm_vertical_profile_g"):
        return []
    if m == "vertical_profile_g":
        return ["roi_profile_g_mean_by_y"]
    if m in METRIC_TO_COLUMNS:
        a, b = METRIC_TO_COLUMNS[m]
        return [a, b]
    return []


def parquet_columns_union_for_metrics(metrics: list[str]) -> list[str]:
    """Объединение колонок для batch; стабильный порядок для воспроизводимости."""
    names: set[str] = set()
    for raw in metrics:
        m = str(raw or "").strip().lower()
        if m not in ALLOWED_METRICS:
            continue
        names.update(parquet_columns_for_metric(m))
    return sorted(names)


def read_parquet_for_histogram(pd_module, parquet_path: Path, columns: list[str]):
    """Читает только указанные колонки; при пустом списке — одна лёгкая колонка-заглушка."""
    if columns:
        return pd_module.read_parquet(parquet_path, columns=columns)
    return pd_module.read_parquet(parquet_path, columns=[_PARQUET_STUB_COLUMN])


def read_payload() -> dict:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def parse_values(series_values) -> np.ndarray:
    if not isinstance(series_values, list):
        return np.array([], dtype=np.float32)
    parts = []
    for v in series_values:
        if v is None:
            continue
        candidate = v
        if isinstance(candidate, str):
            s = candidate.strip()
            if not s:
                continue
            try:
                candidate = json.loads(s)
            except Exception:
                continue
        if isinstance(candidate, (list, tuple)):
            if len(candidate) == 0:
                continue
        elif isinstance(candidate, np.ndarray):
            if candidate.size == 0:
                continue
        else:
            try:
                candidate = candidate.as_py() if hasattr(candidate, "as_py") else list(candidate)
            except Exception:
                try:
                    candidate = np.asarray(candidate)
                except Exception:
                    continue

        arr = np.asarray(candidate, dtype=np.float32).ravel()
        if arr.size == 0:
            continue
        finite = arr[np.isfinite(arr)]
        if finite.size:
            parts.append(finite)
    if not parts:
        return np.array([], dtype=np.float32)
    return np.concatenate(parts)


def histogram_for(values: np.ndarray, edges: np.ndarray) -> list[int]:
    if values.size == 0:
        return [0] * (len(edges) - 1)
    counts, _ = np.histogram(values, bins=edges)
    return counts.astype(np.int64).tolist()


def build_na_response(metric: str, parquet_path: Path, bins: int, reason: str) -> dict:
    return {
        "ok": True,
        "parquetPath": str(parquet_path),
        "bins": bins,
        "edges": [],
        "laserCounts": [],
        "bgCounts": [],
        "laserN": 0,
        "bgN": 0,
        "minValue": None,
        "maxValue": None,
        "minExg": None,
        "maxExg": None,
        "metric": metric,
        "singleSeries": True,
        "histogramAvailable": False,
        "reason": reason,
    }


def clamp_bins(bins: int) -> int:
    return max(8, min(1024, int(bins)))


def compute_histogram_for_metric(df, parquet_path: Path, metric: str, bins: int) -> dict:
    """Один расчёт; возвращает dict с ok: True (как single-mode)."""
    metric = str(metric or "").strip().lower()
    bins = clamp_bins(bins)

    if metric in ("component_aspect_ratio", "fwhm_vertical_profile_g"):
        return build_na_response(
            metric=metric,
            parquet_path=parquet_path,
            bins=bins,
            reason="n/a for histogram: metric is scalar per frame, not pixel distribution",
        )
    if metric != "vertical_profile_g" and metric not in METRIC_TO_COLUMNS:
        raise RuntimeError(f"Unsupported metric: {metric}")

    single_series = metric == "vertical_profile_g"
    if single_series:
        laser_col = "roi_profile_g_mean_by_y"
        if laser_col not in df.columns:
            raise RuntimeError(f"Parquet does not contain column: {laser_col}")
        laser = parse_values(df[laser_col].tolist())
        bg = np.array([], dtype=np.float32)
    else:
        laser_col, bg_col = METRIC_TO_COLUMNS[metric]
        if laser_col not in df.columns or bg_col not in df.columns:
            raise RuntimeError(f"Parquet does not contain columns: {laser_col}/{bg_col}")
        laser = parse_values(df[laser_col].tolist())
        bg = parse_values(df[bg_col].tolist())
    all_vals = (
        np.concatenate([x for x in [laser, bg] if x.size > 0])
        if (laser.size > 0 or bg.size > 0)
        else np.array([], dtype=np.float32)
    )

    if all_vals.size == 0:
        edges = np.linspace(-1.0, 1.0, bins + 1, dtype=np.float32)
    else:
        lo = float(np.min(all_vals))
        hi = float(np.max(all_vals))
        if not math.isfinite(lo) or not math.isfinite(hi):
            lo, hi = -1.0, 1.0
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, bins + 1, dtype=np.float32)

    laser_counts = histogram_for(laser, edges)
    bg_counts = histogram_for(bg, edges)

    return {
        "ok": True,
        "parquetPath": str(parquet_path),
        "bins": bins,
        "edges": edges.astype(np.float64).tolist(),
        "laserCounts": laser_counts,
        "bgCounts": bg_counts,
        "laserN": int(laser.size),
        "bgN": int(bg.size),
        "minValue": float(edges[0]),
        "maxValue": float(edges[-1]),
        "minExg": float(edges[0]),
        "maxExg": float(edges[-1]),
        "metric": metric,
        "singleSeries": single_series,
        "histogramAvailable": True,
        "reason": "",
    }


def main() -> int:
    try:
        payload = read_payload()
        run_dir_raw = str(payload.get("runDir") or "").strip()
        if not run_dir_raw:
            raise RuntimeError("runDir is required")
        run_dir = Path(run_dir_raw)
        parquet_name = str(payload.get("parquetFileName") or "points_analysis.parquet").strip()
        bins = clamp_bins(int(payload.get("bins") or 128))

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            raise RuntimeError(f"Parquet not found: {parquet_path}")

        import pandas as pd  # type: ignore

        is_batch = bool(payload.get("batch"))
        if is_batch:
            raw_metrics = payload.get("metrics")
            if isinstance(raw_metrics, list) and len(raw_metrics) > 0:
                metrics_list = [str(m).strip().lower() for m in raw_metrics]
            else:
                metrics_list = list(DEFAULT_HISTOGRAM_METRICS)

            batch_cols = parquet_columns_union_for_metrics(metrics_list)
            df = read_parquet_for_histogram(pd, parquet_path, batch_cols)
            results = {}
            for m in metrics_list:
                if m not in ALLOWED_METRICS:
                    results[m] = {"ok": False, "error": f"Unsupported metric: {m}"}
                    continue
                try:
                    results[m] = compute_histogram_for_metric(df, parquet_path, m, bins)
                except Exception as exc:
                    results[m] = {"ok": False, "error": str(exc)}

            out = {
                "ok": True,
                "batch": True,
                "parquetPath": str(parquet_path),
                "bins": bins,
                "results": results,
            }
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        metric = str(payload.get("metric") or "exg").strip().lower()
        single_cols = parquet_columns_for_metric(metric)
        df = read_parquet_for_histogram(pd, parquet_path, single_cols)
        out = compute_histogram_for_metric(df, parquet_path, metric, bins)
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
