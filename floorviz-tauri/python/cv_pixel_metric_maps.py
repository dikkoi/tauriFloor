#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Карты метрик по ROI BGR (те же формулы, что cv_points_metrics_to_parquet).
Ленивый расчёт только запрошенных имён.
"""
from __future__ import annotations

from typing import Dict, Set

import numpy as np

from cv_points_metrics_to_parquet import (
    compute_exg,
    compute_g_minus_max_rb,
    compute_gradient_magnitude_map,
    compute_g_norm_map,
    compute_hue_map,
    compute_intensity_map,
    compute_lab_a_map,
    compute_local_contrast_map,
)


def compute_metric_maps_lazy(roi_bgr: np.ndarray, metrics: Set[str]) -> Dict[str, np.ndarray]:
    """Возвращает dict каноническое_имя -> float32 (H, W)."""
    if not metrics:
        return {}
    out: Dict[str, np.ndarray] = {}
    g_map: np.ndarray | None = None
    exg_map: np.ndarray | None = None

    def get_g() -> np.ndarray:
        nonlocal g_map
        if g_map is None:
            g_map = roi_bgr[:, :, 1].astype(np.float32)
        return g_map

    def get_exg() -> np.ndarray:
        nonlocal exg_map
        if exg_map is None:
            exg_map = compute_exg(roi_bgr)
        return exg_map

    for m in sorted(metrics):
        if m in out:
            continue
        if m == "g":
            out["g"] = get_g()
        elif m == "exg":
            out["exg"] = get_exg()
        elif m == "gmaxrb":
            out["gmaxrb"] = compute_g_minus_max_rb(roi_bgr)
        elif m == "local_contrast_g":
            out["local_contrast_g"] = compute_local_contrast_map(get_g())
        elif m == "local_contrast_exg":
            out["local_contrast_exg"] = compute_local_contrast_map(get_exg())
        elif m == "hue":
            out["hue"] = compute_hue_map(roi_bgr)
        elif m == "g_norm":
            out["g_norm"] = compute_g_norm_map(roi_bgr)
        elif m == "lab_a":
            out["lab_a"] = compute_lab_a_map(roi_bgr)
        elif m == "intensity":
            out["intensity"] = compute_intensity_map(roi_bgr)
        elif m == "grad_mag":
            out["grad_mag"] = compute_gradient_magnitude_map(get_g())
        elif m == "r":
            out["r"] = roi_bgr[:, :, 2].astype(np.float32)
        elif m == "b":
            out["b"] = roi_bgr[:, :, 0].astype(np.float32)
        else:
            raise KeyError(f"Неизвестная метрика для карты: {m}")
    return out
