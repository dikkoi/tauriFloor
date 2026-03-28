#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Общая сборка матрицы признаков X и меток y из points_analysis.parquet
(согласованные длины списков laser_* / bg_* по кадрам).
Используется cv_parquet_decision_tree.py и cv_parquet_evaluate_rule.py.
"""
from __future__ import annotations

import json
import sys
from typing import Any, List, Sequence, Tuple

import numpy as np

# Совпадает с cv_parquet_metrics_roc_pr / scatter2d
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

DEFAULT_MAX_SAMPLES_PER_CLASS = 50_000


def build_xy_from_parquet(
    df: Any,
    metrics: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """
    Возвращает X (n, n_features), y (n,), length_mismatch_frames, aligned_rows, skipped_empty.
    """
    laser_prefix = "laser_"
    cols_per_metric = []
    for m in metrics:
        lc, bc = METRIC_TO_COLUMNS[m]
        cols_per_metric.append((lc, bc))

    n_frames = len(df)
    parts_x: List[np.ndarray] = []
    parts_y: List[np.ndarray] = []
    length_mismatch_frames = 0
    skipped_empty = 0

    for fi in range(n_frames):
        row = df.iloc[fi]
        for prefix in (laser_prefix, "bg_"):
            arrays = []
            for (lc, bc), _m in zip(cols_per_metric, metrics):
                col = lc if prefix == laser_prefix else bc
                cell = row[col]
                if cell is None:
                    arrays.append(np.array([], dtype=np.float32))
                    continue
                if isinstance(cell, (list, tuple)):
                    arr = np.asarray(cell, dtype=np.float32).ravel()
                else:
                    try:
                        arr = np.asarray(cell, dtype=np.float32).ravel()
                    except Exception:
                        arrays.append(np.array([], dtype=np.float32))
                        continue
                if arr.size:
                    arr = arr[np.isfinite(arr)]
                arrays.append(arr if arr.size else np.array([], dtype=np.float32))

            lens = [int(a.size) for a in arrays]
            if not lens or min(lens) == 0:
                skipped_empty += 1
                continue
            if len(set(lens)) > 1:
                length_mismatch_frames += 1
                print(
                    f"cv_parquet_pixel_features: length mismatch frame={fi} class={prefix[:-1]} "
                    f"metrics_lengths={dict(zip(metrics, lens))}",
                    file=sys.stderr,
                )
            m = min(lens)
            block = np.column_stack([a[:m] for a in arrays]).astype(np.float64, copy=False)
            label = 1 if prefix == laser_prefix else 0
            parts_x.append(block)
            parts_y.append(np.full(m, label, dtype=np.int32))

    if not parts_x:
        return (
            np.empty((0, len(metrics)), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
            length_mismatch_frames,
            0,
            skipped_empty,
        )

    X = np.vstack(parts_x)
    y = np.concatenate(parts_y)
    aligned_rows = int(X.shape[0])
    return X, y, length_mismatch_frames, aligned_rows, skipped_empty


def subsample_xy(
    X: np.ndarray, y: np.ndarray, max_per_class: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Стратифицированное прореживание: не больше max_per_class точек каждого класса."""
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    sub = False
    take0 = idx0
    take1 = idx1
    if idx0.size > max_per_class:
        take0 = rng.choice(idx0, size=max_per_class, replace=False)
        sub = True
    if idx1.size > max_per_class:
        take1 = rng.choice(idx1, size=max_per_class, replace=False)
        sub = True
    idx = np.concatenate([take0, take1])
    rng.shuffle(idx)
    return X[idx], y[idx], sub


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Аналог train_test_split(..., stratify=y) без sklearn."""
    rng = np.random.default_rng(random_state)
    test_parts: List[np.ndarray] = []
    train_parts: List[np.ndarray] = []
    for label in (0, 1):
        idx = np.where(y == label)[0].copy()
        rng.shuffle(idx)
        n = len(idx)
        if n == 0:
            continue
        n_test = int(round(n * test_size))
        if n_test < 1:
            n_test = 1
        if n_test >= n and n > 1:
            n_test = n - 1
        test_parts.append(idx[:n_test])
        train_parts.append(idx[n_test:])
    test_idx = np.concatenate(test_parts) if test_parts else np.array([], dtype=np.int64)
    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    rng.shuffle(test_idx)
    rng.shuffle(train_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
