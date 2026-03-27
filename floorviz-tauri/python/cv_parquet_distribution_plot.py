#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import sys
from pathlib import Path

import numpy as np


def read_payload() -> dict:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def parse_list_values(series_values) -> np.ndarray:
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


def parse_scalar_values(series_values) -> np.ndarray:
    out = []
    if not isinstance(series_values, list):
        return np.array([], dtype=np.float32)
    for v in series_values:
        if v is None:
            continue
        n = None
        if isinstance(v, (int, float, np.integer, np.floating)):
            n = float(v)
        elif hasattr(v, "as_py"):
            try:
                n = float(v.as_py())
            except Exception:
                n = None
        if n is None or not np.isfinite(n):
            continue
        out.append(n)
    if not out:
        return np.array([], dtype=np.float32)
    return np.asarray(out, dtype=np.float32)


def sample_values(values: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if values.size <= limit:
        return values
    rng = np.random.default_rng(seed)
    idx = rng.choice(values.size, size=limit, replace=False)
    return values[idx]


def make_unavailable(
    metric: str,
    plot_type: str,
    parquet_path: Path,
    reason_code: str,
    reason_message: str,
    supported_plot_types: list[str],
) -> dict:
    return {
        "ok": True,
        "metric": metric,
        "plotType": plot_type,
        "parquetPath": str(parquet_path),
        "plotAvailable": False,
        "supportedPlotTypes": supported_plot_types,
        "singleSeries": False,
        "scalarOnly": False,
        "reasonCode": reason_code,
        "reasonMessage": reason_message,
        "laserValues": [],
        "bgValues": [],
        "laserNRaw": 0,
        "bgNRaw": 0,
        "laserNSampled": 0,
        "bgNSampled": 0,
    }


def main() -> int:
    try:
        payload = read_payload()
        run_dir_raw = str(payload.get("runDir") or "").strip()
        if not run_dir_raw:
            raise RuntimeError("runDir is required")
        run_dir = Path(run_dir_raw)
        parquet_name = str(payload.get("parquetFileName") or "points_analysis.parquet").strip()
        metric = str(payload.get("metric") or "exg").strip().lower()
        plot_type = str(payload.get("plotType") or "box").strip().lower()
        default_limit = 100000 if plot_type == "violin" else 120000
        max_points = int(payload.get("maxPointsPerClass") or default_limit)
        max_points = max(1000, min(200000, max_points))
        seed = int(payload.get("seed") or 42)

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            raise RuntimeError(f"Parquet not found: {parquet_path}")

        import pandas as pd  # type: ignore

        df = pd.read_parquet(parquet_path)
        pixel_metric_to_columns = {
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

        single_series = False
        scalar_only = False
        supported_plot_types = ["box", "violin"]
        if metric == "vertical_profile_g":
            col = "roi_profile_g_mean_by_y"
            if col not in df.columns:
                raise RuntimeError(f"Parquet does not contain column: {col}")
            laser_raw = parse_list_values(df[col].tolist())
            bg_raw = np.array([], dtype=np.float32)
            single_series = True
        elif metric == "component_aspect_ratio":
            col = "component_aspect_ratio_max"
            if col not in df.columns:
                raise RuntimeError(f"Parquet does not contain column: {col}")
            laser_raw = parse_scalar_values(df[col].tolist())
            bg_raw = np.array([], dtype=np.float32)
            single_series = True
            scalar_only = True
            supported_plot_types = ["box"]
        elif metric == "fwhm_vertical_profile_g":
            col = "fwhm_vertical_profile_g_value"
            if col not in df.columns:
                raise RuntimeError(f"Parquet does not contain column: {col}")
            laser_raw = parse_scalar_values(df[col].tolist())
            bg_raw = np.array([], dtype=np.float32)
            single_series = True
            scalar_only = True
            supported_plot_types = ["box"]
        elif metric in pixel_metric_to_columns:
            laser_col, bg_col = pixel_metric_to_columns[metric]
            if laser_col not in df.columns or bg_col not in df.columns:
                raise RuntimeError(f"Parquet does not contain columns: {laser_col}/{bg_col}")
            laser_raw = parse_list_values(df[laser_col].tolist())
            bg_raw = parse_list_values(df[bg_col].tolist())
        else:
            out = make_unavailable(
                metric=metric,
                plot_type=plot_type,
                parquet_path=parquet_path,
                reason_code="unsupported_metric",
                reason_message=f"Unsupported metric: {metric}",
                supported_plot_types=supported_plot_types,
            )
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        if plot_type not in supported_plot_types:
            out = make_unavailable(
                metric=metric,
                plot_type=plot_type,
                parquet_path=parquet_path,
                reason_code="unsupported_plot_type",
                reason_message=f"Plot type '{plot_type}' is not supported for metric '{metric}'",
                supported_plot_types=supported_plot_types,
            )
            out["singleSeries"] = single_series
            out["scalarOnly"] = scalar_only
            out["laserNRaw"] = int(laser_raw.size)
            out["bgNRaw"] = int(bg_raw.size)
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        laser_sampled = sample_values(laser_raw, max_points, seed)
        bg_sampled = sample_values(bg_raw, max_points, seed + 1)

        if laser_sampled.size == 0 and bg_sampled.size == 0:
            out = make_unavailable(
                metric=metric,
                plot_type=plot_type,
                parquet_path=parquet_path,
                reason_code="empty_series",
                reason_message="No valid values for selected metric",
                supported_plot_types=supported_plot_types,
            )
            out["singleSeries"] = single_series
            out["scalarOnly"] = scalar_only
            out["laserNRaw"] = int(laser_raw.size)
            out["bgNRaw"] = int(bg_raw.size)
            out["laserNSampled"] = int(laser_sampled.size)
            out["bgNSampled"] = int(bg_sampled.size)
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        out = {
            "ok": True,
            "metric": metric,
            "plotType": plot_type,
            "parquetPath": str(parquet_path),
            "plotAvailable": True,
            "supportedPlotTypes": supported_plot_types,
            "singleSeries": single_series,
            "scalarOnly": scalar_only,
            "reasonCode": None,
            "reasonMessage": "",
            "laserValues": laser_sampled.astype(np.float64).tolist(),
            "bgValues": bg_sampled.astype(np.float64).tolist(),
            "laserNRaw": int(laser_raw.size),
            "bgNRaw": int(bg_raw.size),
            "laserNSampled": int(laser_sampled.size),
            "bgNSampled": int(bg_sampled.size),
        }
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
