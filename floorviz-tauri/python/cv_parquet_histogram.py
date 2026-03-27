#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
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


def main() -> int:
    try:
        payload = read_payload()
        run_dir_raw = str(payload.get("runDir") or "").strip()
        if not run_dir_raw:
            raise RuntimeError("runDir is required")
        run_dir = Path(run_dir_raw)
        parquet_name = str(payload.get("parquetFileName") or "points_analysis.parquet").strip()
        metric = str(payload.get("metric") or "exg").strip().lower()
        bins = int(payload.get("bins") or 128)
        bins = max(8, min(1024, bins))

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            raise RuntimeError(f"Parquet not found: {parquet_path}")

        import pandas as pd  # type: ignore

        df = pd.read_parquet(parquet_path)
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
        if metric in ("component_aspect_ratio", "fwhm_vertical_profile_g"):
            out = build_na_response(
                metric=metric,
                parquet_path=parquet_path,
                bins=bins,
                reason="n/a for histogram: metric is scalar per frame, not pixel distribution",
            )
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
            return 0
        if metric != "vertical_profile_g" and metric not in metric_to_columns:
            raise RuntimeError(f"Unsupported metric: {metric}")

        single_series = metric == "vertical_profile_g"
        if single_series:
            laser_col = "roi_profile_g_mean_by_y"
            if laser_col not in df.columns:
                raise RuntimeError(f"Parquet does not contain column: {laser_col}")
            # ROI vertical profile is single-series by definition in current parquet schema.
            laser = parse_values(df[laser_col].tolist())
            bg = np.array([], dtype=np.float32)
        else:
            laser_col, bg_col = metric_to_columns[metric]
            if laser_col not in df.columns or bg_col not in df.columns:
                raise RuntimeError(f"Parquet does not contain columns: {laser_col}/{bg_col}")
            laser = parse_values(df[laser_col].tolist())
            bg = parse_values(df[bg_col].tolist())
        all_vals = np.concatenate([x for x in [laser, bg] if x.size > 0]) if (laser.size > 0 or bg.size > 0) else np.array([], dtype=np.float32)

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

        out = {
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
            # Backward compatibility with existing UI fields.
            "minExg": float(edges[0]),
            "maxExg": float(edges[-1]),
            "metric": metric,
            "singleSeries": single_series,
            "histogramAvailable": True,
            "reason": "",
        }
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
