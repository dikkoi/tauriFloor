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
    rows = []
    for v in series_values:
        if v is None:
            rows.append(np.array([], dtype=np.float32))
            continue
        candidate = v
        if isinstance(candidate, str):
            s = candidate.strip()
            if not s:
                rows.append(np.array([], dtype=np.float32))
                continue
            try:
                candidate = json.loads(s)
            except Exception:
                rows.append(np.array([], dtype=np.float32))
                continue
        try:
            arr = np.asarray(candidate, dtype=np.float32).ravel()
        except Exception:
            try:
                candidate = candidate.as_py() if hasattr(candidate, "as_py") else list(candidate)
                arr = np.asarray(candidate, dtype=np.float32).ravel()
            except Exception:
                rows.append(np.array([], dtype=np.float32))
                continue
        if arr.size:
            arr = arr[np.isfinite(arr)]
        rows.append(arr if arr.size else np.array([], dtype=np.float32))
    return np.array(rows, dtype=object)


def make_unavailable(
    parquet_path: Path,
    x_metric: str,
    y_metric: str,
    reason_code: str,
    reason_message: str,
) -> dict:
    return {
        "ok": True,
        "plotAvailable": False,
        "reasonCode": reason_code,
        "reasonMessage": reason_message,
        "parquetPath": str(parquet_path),
        "xMetric": x_metric,
        "yMetric": y_metric,
        "laserPoints": [],
        "bgPoints": [],
        "laserNRaw": 0,
        "bgNRaw": 0,
        "laserNSampled": 0,
        "bgNSampled": 0,
    }


def rows_to_pairs(xs_rows: np.ndarray, ys_rows: np.ndarray) -> np.ndarray:
    n = min(len(xs_rows), len(ys_rows))
    parts = []
    for i in range(n):
        xs = xs_rows[i]
        ys = ys_rows[i]
        if xs.size == 0 or ys.size == 0:
            continue
        m = min(xs.size, ys.size)
        if m <= 0:
            continue
        pair = np.column_stack((xs[:m], ys[:m])).astype(np.float32, copy=False)
        if pair.size:
            parts.append(pair)
    if not parts:
        return np.empty((0, 2), dtype=np.float32)
    out = np.vstack(parts)
    finite_mask = np.isfinite(out[:, 0]) & np.isfinite(out[:, 1])
    return out[finite_mask]


def sample_points(points: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if points.shape[0] <= limit:
        return points
    rng = np.random.default_rng(seed)
    idx = rng.choice(points.shape[0], size=limit, replace=False)
    return points[idx]


def main() -> int:
    try:
        payload = read_payload()
        run_dir_raw = str(payload.get("runDir") or "").strip()
        if not run_dir_raw:
            out = make_unavailable(Path("."), "", "", "invalid_request", "runDir is required")
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0
        run_dir = Path(run_dir_raw)
        parquet_name = str(payload.get("parquetFileName") or "points_analysis.parquet").strip()
        x_metric = str(payload.get("xMetric") or "").strip().lower()
        y_metric = str(payload.get("yMetric") or "").strip().lower()
        if not x_metric or not y_metric:
            out = make_unavailable(run_dir / parquet_name, x_metric, y_metric, "invalid_request", "xMetric and yMetric are required")
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        max_points = int(payload.get("maxPointsPerClass") or 100000)
        max_points = max(1000, min(150000, max_points))
        seed = int(payload.get("seed") or 42)

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            out = make_unavailable(parquet_path, x_metric, y_metric, "invalid_request", f"Parquet not found: {parquet_path}")
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        metric_to_columns = {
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
        unsupported_metrics = {
            "vertical_profile_g",
            "component_aspect_ratio",
            "fwhm_vertical_profile_g",
        }
        if x_metric in unsupported_metrics or y_metric in unsupported_metrics:
            out = make_unavailable(
                parquet_path,
                x_metric,
                y_metric,
                "unsupported_metric_for_scatter",
                "Selected metric is unsupported for scatter2d in MVP",
            )
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0
        if x_metric not in metric_to_columns or y_metric not in metric_to_columns:
            out = make_unavailable(
                parquet_path,
                x_metric,
                y_metric,
                "metric_not_found",
                "Metric is not available",
            )
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        import pandas as pd  # type: ignore

        df = pd.read_parquet(parquet_path)
        x_laser_col, x_bg_col = metric_to_columns[x_metric]
        y_laser_col, y_bg_col = metric_to_columns[y_metric]
        required_cols = [x_laser_col, x_bg_col, y_laser_col, y_bg_col]
        for c in required_cols:
            if c not in df.columns:
                out = make_unavailable(
                    parquet_path,
                    x_metric,
                    y_metric,
                    "metric_not_found",
                    f"Parquet does not contain column: {c}",
                )
                sys.stdout.write(json.dumps(out, ensure_ascii=False))
                return 0

        x_laser_rows = parse_list_values(df[x_laser_col].tolist())
        y_laser_rows = parse_list_values(df[y_laser_col].tolist())
        x_bg_rows = parse_list_values(df[x_bg_col].tolist())
        y_bg_rows = parse_list_values(df[y_bg_col].tolist())

        laser_points_raw = rows_to_pairs(x_laser_rows, y_laser_rows)
        bg_points_raw = rows_to_pairs(x_bg_rows, y_bg_rows)
        laser_points = sample_points(laser_points_raw, max_points, seed)
        bg_points = sample_points(bg_points_raw, max_points, seed + 1)

        if laser_points.shape[0] == 0 and bg_points.shape[0] == 0:
            out = make_unavailable(
                parquet_path,
                x_metric,
                y_metric,
                "empty_series",
                "No valid points for selected metric pair",
            )
            out["laserNRaw"] = int(laser_points_raw.shape[0])
            out["bgNRaw"] = int(bg_points_raw.shape[0])
            out["laserNSampled"] = int(laser_points.shape[0])
            out["bgNSampled"] = int(bg_points.shape[0])
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0

        out = {
            "ok": True,
            "plotAvailable": True,
            "reasonCode": None,
            "reasonMessage": "",
            "parquetPath": str(parquet_path),
            "xMetric": x_metric,
            "yMetric": y_metric,
            "laserPoints": laser_points.astype(np.float64).tolist(),
            "bgPoints": bg_points.astype(np.float64).tolist(),
            "laserNRaw": int(laser_points_raw.shape[0]),
            "bgNRaw": int(bg_points_raw.shape[0]),
            "laserNSampled": int(laser_points.shape[0]),
            "bgNSampled": int(bg_points.shape[0]),
        }
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
