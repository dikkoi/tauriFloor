#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROC AUC, Youden J, Otsu threshold, Precision–Recall по метрикам Parquet (laser vs background).

- auc: max(auc_raw, 1−auc_raw) для отчёта; aucRaw — Mann–Whitney на исходном score (до инверсии полярности).
- Полярность: если auc_raw < 0.5, score инвертируется (−score), иначе класс 1 = больший score.
- Youden / PR: точки ROC только на концах блоков одинакового score (корректные пороги при ties).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Согласовано с cv_parquet_histogram.py (без vertical_profile_g — нет пары laser/bg)
DEFAULT_METRICS = [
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

MAX_SAMPLES_PER_CLASS = 50_000
PR_DOWNSAMPLE = 256
OTSU_BINS = 256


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


def subsample_class(arr: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n <= max_n:
        return arr.astype(np.float64, copy=False)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_n, replace=False)
    return arr[idx].astype(np.float64, copy=False)


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Средние ранги для связок (как scipy.stats.rankdata(..., method='average'))."""
    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return x
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def auc_mann_whitney(y: np.ndarray, s: np.ndarray) -> float:
    """AUC для бинарных y in {0,1}, s — score (выше = больше похоже на класс 1)."""
    y = y.astype(np.int32)
    s = s.astype(np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata_average(s)
    s_pos = float(np.sum(r[y == 1]))
    return (s_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def otsu_threshold_from_histogram(hist: np.ndarray, bin_edges: np.ndarray) -> float:
    """Порог Оцу по уже посчитанной гистограмме (как в otsu_threshold после np.histogram)."""
    hist = np.asarray(hist, dtype=np.float64)
    total = hist.sum()
    if total <= 0:
        return float("nan")
    p = hist / total
    omega = np.cumsum(p)
    i_arr = np.arange(len(p), dtype=np.float64)
    mu = np.cumsum(p * i_arr)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega) + 1e-12
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    idx = int(np.argmax(sigma_b2))
    t = 0.5 * (float(bin_edges[idx]) + float(bin_edges[idx + 1]))
    return t


def otsu_threshold_from_laser_bg(
    laser: np.ndarray,
    bg: np.ndarray,
    *,
    inverted: bool,
    n_bins: int = OTSU_BINS,
) -> float:
    """
    Оцу на объединении laser/bg без np.concatenate: сумма гистограмм с общими границами.
    inverted=True соответствует otsu_threshold(np.concatenate([-laser, -bg])).
    """
    laser = laser[np.isfinite(laser)]
    bg = bg[np.isfinite(bg)]
    if laser.size == 0 or bg.size == 0:
        return float("nan")
    lo_o = min(float(np.min(laser)), float(np.min(bg)))
    hi_o = max(float(np.max(laser)), float(np.max(bg)))
    if not math.isfinite(lo_o) or not math.isfinite(hi_o) or hi_o <= lo_o:
        return float(lo_o)
    if inverted:
        lo_r, hi_r = -hi_o, -lo_o
        hist_l, edges = np.histogram(-laser, bins=n_bins, range=(lo_r, hi_r))
        hist_b, _ = np.histogram(-bg, bins=n_bins, range=(lo_r, hi_r))
    else:
        hist_l, edges = np.histogram(laser, bins=n_bins, range=(lo_o, hi_o))
        hist_b, _ = np.histogram(bg, bins=n_bins, range=(lo_o, hi_o))
    hist = hist_l.astype(np.float64) + hist_b.astype(np.float64)
    return otsu_threshold_from_histogram(hist, edges)


def otsu_threshold(values: np.ndarray, n_bins: int = OTSU_BINS) -> float:
    v = values[np.isfinite(values)]
    if v.size < 2:
        return float("nan")
    lo, hi = float(np.min(v)), float(np.max(v))
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return float(lo)
    hist, bin_edges = np.histogram(v, bins=n_bins, range=(lo, hi))
    return otsu_threshold_from_histogram(hist, bin_edges)


def roc_youden_pr_at_unique_thresholds(
    y: np.ndarray, s: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Youden-порог и PR только на концах блоков одинакового score (после сортировки по убыванию s).
    Возвращает youden_threshold, precision[], recall[] (до прореживания).
    """
    y = y.astype(np.int32)
    s = s.astype(np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan"), np.array([]), np.array([])

    order = np.argsort(-s)
    y_s = y[order]
    s_s = s[order]
    n = int(y_s.size)

    tp_cum = np.cumsum(y_s == 1)
    fp_cum = np.cumsum(y_s == 0)

    prec_list: List[float] = []
    rec_list: List[float] = []
    tpr_list: List[float] = []
    fpr_list: List[float] = []
    thr_list: List[float] = []

    i = 0
    while i < n:
        j = i + 1
        while j < n and s_s[j] == s_s[i]:
            j += 1
        k = j - 1
        tp = int(tp_cum[k])
        fp = int(fp_cum[k])
        tpr = tp / n_pos
        fpr = fp / n_neg
        prec = tp / max(tp + fp, 1)
        rec = tp / n_pos
        prec_list.append(prec)
        rec_list.append(rec)
        tpr_list.append(tpr)
        fpr_list.append(fpr)
        thr_list.append(float(s_s[k]))
        i = j

    tpr_a = np.array(tpr_list, dtype=np.float64)
    fpr_a = np.array(fpr_list, dtype=np.float64)
    j_idx = int(np.argmax(tpr_a - fpr_a))
    youden_thr = float(thr_list[j_idx])

    precision = np.array(prec_list, dtype=np.float64)
    recall = np.array(rec_list, dtype=np.float64)
    return youden_thr, precision, recall


def downsample_pr_by_recall(precision: np.ndarray, recall: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Равномерная сетка по recall; при дубликатах recall — max precision."""
    if precision.size == 0:
        return np.array([]), np.array([])
    m = int(precision.size)
    if m <= n:
        return precision, recall
    order = np.argsort(recall, kind="mergesort")
    r = recall[order]
    p = precision[order]
    unique_r: List[float] = []
    unique_p: List[float] = []
    i = 0
    while i < m:
        j = i + 1
        while j < m and r[j] == r[i]:
            j += 1
        unique_r.append(float(r[i]))
        unique_p.append(float(np.max(p[i:j])))
        i = j
    ru = np.array(unique_r, dtype=np.float64)
    pu = np.array(unique_p, dtype=np.float64)
    targets = np.linspace(0.0, 1.0, n)
    p_out = np.interp(targets, ru, pu, left=float(pu[0]), right=float(pu[-1]))
    return p_out, targets


def extract_laser_bg(df: Any, metric: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    metric = str(metric or "").strip().lower()
    if metric in ("component_aspect_ratio", "fwhm_vertical_profile_g"):
        return None, None, "scalar-only: нет пары laser/bg в parquet для ROC"
    if metric not in METRIC_TO_COLUMNS:
        return None, None, f"неподдерживаемая метрика: {metric}"
    lc, bc = METRIC_TO_COLUMNS[metric]
    if lc not in df.columns or bc not in df.columns:
        return None, None, f"нет колонок {lc}/{bc}"
    laser = parse_values(df[lc].tolist())
    bg = parse_values(df[bc].tolist())
    return laser, bg, None


def subsample_seeds_for_metric(base_seed: int, metric: str) -> Tuple[int, int]:
    h = int(hashlib.md5(metric.encode("utf-8")).hexdigest()[:8], 16)
    off = h % 1_000_000
    s0 = base_seed + off
    return s0, s0 + 1


def compute_one_metric(
    laser: np.ndarray,
    bg: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    laser = laser[np.isfinite(laser)]
    bg = bg[np.isfinite(bg)]
    if laser.size == 0 or bg.size == 0:
        return {
            "ok": False,
            "error": "пустой laser или фон",
            "auc": None,
            "youdenThreshold": None,
            "otsuThreshold": None,
            "polarity": "none",
            "subsampled": False,
            "precision": [],
            "recall": [],
        }

    laser_s = subsample_class(laser, MAX_SAMPLES_PER_CLASS, seed)
    bg_s = subsample_class(bg, MAX_SAMPLES_PER_CLASS, seed + 1)
    subsampled = laser.size > MAX_SAMPLES_PER_CLASS or bg.size > MAX_SAMPLES_PER_CLASS

    y = np.concatenate([np.ones(laser_s.size, dtype=np.int32), np.zeros(bg_s.size, dtype=np.int32)])
    score = np.concatenate([laser_s, bg_s])

    # Mann–Whitney на исходной шкале (до инверсии)
    auc_raw = auc_mann_whitney(y, score)

    if not math.isfinite(auc_raw):
        auc_rep = None
        polarity = "none"
        score_eff = score
        otsu_inverted = False
    else:
        auc_rep = float(max(auc_raw, 1.0 - auc_raw))
        if auc_raw < 0.5:
            polarity = "inverted"
            score_eff = -score
            otsu_inverted = True
        else:
            polarity = "normal"
            score_eff = score
            otsu_inverted = False

    youden_eff, precision, recall = roc_youden_pr_at_unique_thresholds(y, score_eff)
    precision, recall = downsample_pr_by_recall(precision, recall, PR_DOWNSAMPLE)

    if polarity == "inverted":
        youden_thr = float(-youden_eff) if math.isfinite(youden_eff) else float("nan")
    else:
        youden_thr = float(youden_eff) if math.isfinite(youden_eff) else float("nan")

    otsu_t = otsu_threshold_from_laser_bg(laser, bg, inverted=otsu_inverted)
    if polarity == "inverted":
        otsu_thr = float(-otsu_t) if math.isfinite(otsu_t) else None
    else:
        otsu_thr = float(otsu_t) if math.isfinite(otsu_t) else None

    return {
        "ok": True,
        "error": None,
        "auc": auc_rep,
        "aucRaw": float(auc_raw) if math.isfinite(auc_raw) else None,
        "youdenThreshold": youden_thr if math.isfinite(youden_thr) else None,
        "otsuThreshold": otsu_thr,
        "polarity": polarity,
        "subsampled": subsampled,
        "precision": precision.astype(float).tolist(),
        "recall": recall.astype(float).tolist(),
        "nLaser": int(laser.size),
        "nBg": int(bg.size),
    }


def write_json_stdout(obj: Any) -> None:
    """UTF-8 bytes: Windows cp1251 stdout не ломает Unicode в JSON."""
    b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(b)


def main() -> int:
    try:
        payload = read_payload()
        run_dir_raw = str(payload.get("runDir") or "").strip()
        if not run_dir_raw:
            raise RuntimeError("runDir is required")
        run_dir = Path(run_dir_raw)
        parquet_name = str(payload.get("parquetFileName") or "points_analysis.parquet").strip()
        seed = int(payload.get("seed") or 42)

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            raise RuntimeError(f"Parquet not found: {parquet_path}")

        import pandas as pd  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        if pq.ParquetFile(parquet_path).metadata.num_rows == 0:
            raise RuntimeError("Parquet пуст: нет строк.")

        err_row = {
            "auc": None,
            "youdenThreshold": None,
            "otsuThreshold": None,
            "polarity": "none",
            "precision": [],
            "recall": [],
        }
        rows: List[Dict[str, Any]] = []
        for metric in DEFAULT_METRICS:
            if metric in ("component_aspect_ratio", "fwhm_vertical_profile_g"):
                rows.append(
                    {
                        **err_row,
                        "metric": metric,
                        "ok": False,
                        "error": "scalar-only: нет пары laser/bg в parquet для ROC",
                    }
                )
                continue
            if metric not in METRIC_TO_COLUMNS:
                rows.append(
                    {
                        **err_row,
                        "metric": metric,
                        "ok": False,
                        "error": f"неподдерживаемая метрика: {metric}",
                    }
                )
                continue

            lc, bc = METRIC_TO_COLUMNS[metric]
            df = pd.read_parquet(parquet_path, columns=[lc, bc])
            try:
                laser, bg, err = extract_laser_bg(df, metric)
                if err is not None or laser is None:
                    rows.append(
                        {
                            "metric": metric,
                            "ok": False,
                            "error": err or "n/a",
                            "auc": None,
                            "youdenThreshold": None,
                            "otsuThreshold": None,
                            "polarity": "none",
                            "precision": [],
                            "recall": [],
                        }
                    )
                    continue
                s0, _s1 = subsample_seeds_for_metric(seed, metric)
                one = compute_one_metric(laser, bg, s0)
                one["metric"] = metric
                rows.append(one)
            finally:
                del df

        def sort_key(r: Dict[str, Any]) -> Tuple[float, str]:
            a = r.get("auc")
            if a is None or not isinstance(a, (int, float)) or not math.isfinite(float(a)):
                return (-1.0, str(r.get("metric", "")))
            return (-float(a), str(r.get("metric", "")))

        rows.sort(key=sort_key)

        subsampled_global = any(bool(r.get("subsampled")) for r in rows if r.get("ok"))

        out = {
            "ok": True,
            "parquetPath": str(parquet_path),
            "metrics": rows,
            "subsampledGlobal": subsampled_global,
            "maxSamplesPerClass": MAX_SAMPLES_PER_CLASS,
        }
        write_json_stdout(out)
        return 0
    except Exception as exc:
        write_json_stdout({"ok": False, "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
