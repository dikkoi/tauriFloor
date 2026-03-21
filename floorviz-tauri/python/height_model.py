#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Высота над полом как аффинная функция в плоскости мишени (мм):
    h_mm = a * x_mm + b * y_mm + c

Координаты (x_mm, y_mm) — та же система, что в aruco_calibration._build_world_corners_mm_ordered
(ось x вправо, y вниз, начало в центре маркера TL).

Опорные высоты: восемь углов маркеров нижнего ряда BL и BR (все углы квадратов tl, tr, bl, br).
см. default_reference_points_mm().
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Согласовано с aruco_calibration.MARKER_SIZE_MM / GAP_MM по умолчанию
MARKER_SIZE_MM = 30.0
GAP_MM = 60.0


def spacing_mm(marker_size_mm: float = MARKER_SIZE_MM, gap_mm: float = GAP_MM) -> float:
    return float(marker_size_mm + gap_mm)


def half_side_mm(marker_size_mm: float = MARKER_SIZE_MM) -> float:
    return float(marker_size_mm) / 2.0


def world_corner_mm(
    marker: str,
    corner: str,
    marker_size_mm: float = MARKER_SIZE_MM,
    gap_mm: float = GAP_MM,
) -> tuple[float, float]:
    """
    Мировые (x, y) мм угла маркера.

    marker: "TL" | "TR" | "BR" | "BL" — роль в сетке 2×2.
    corner: "tl" | "tr" | "br" | "bl" — угол внутри квадрата маркера (как в aruco_calibration).

    Центры сетки: TL (0,0), TR (s,0), BR (s,s), BL (0,s), s = marker_size + gap.
    """
    s = spacing_mm(marker_size_mm, gap_mm)
    h = half_side_mm(marker_size_mm)
    centers = {
        "TL": (0.0, 0.0),
        "TR": (s, 0.0),
        "BR": (s, s),
        "BL": (0.0, s),
    }
    if marker not in centers:
        raise ValueError(f"marker must be TL|TR|BR|BL, got {marker!r}")
    cx, cy = centers[marker]
    d = {
        "tl": (cx - h, cy - h),
        "tr": (cx + h, cy - h),
        "br": (cx + h, cy + h),
        "bl": (cx - h, cy + h),
    }
    if corner not in d:
        raise ValueError(f"corner must be tl|tr|br|bl, got {corner!r}")
    x, y = d[corner]
    return float(x), float(y)


@dataclass(frozen=True)
class HeightPlaneCoeffs:
    """h = a*x + b*y + c (мм над полом; x,y — мм в плоскости мишени)."""

    a: float
    b: float
    c: float

    def predict(self, x_mm: float, y_mm: float) -> float:
        return float(self.a * x_mm + self.b * y_mm + self.c)


def fit_height_plane_lstsq(
    points: Sequence[tuple[float, float, float]],
    *,
    rcond: float | None = None,
) -> tuple[HeightPlaneCoeffs, dict[str, float | str]]:
    """
    МНК: по точкам (x_mm, y_mm, h_mm) находит a, b, c для h = a*x + b*y + c.

    Возвращает (коэффициенты, диагностика: residual_rms).
    Если все точки на одной прямой в плоскости XY, ранг матрицы < 3 — решение не единственно;
    numpy.linalg.lstsq даёт минимальную по норме нормальную псевдо-решение; вне прямой
    экстраполяция по «другой» нормали может гулять — см. fit_height_plane_robust.
    """
    pts = list(points)
    if len(pts) < 3:
        raise ValueError("Нужно минимум 3 точки для плоскости h(x,y).")
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    hs = np.array([p[2] for p in pts], dtype=np.float64)
    A = np.column_stack([xs, ys, np.ones_like(xs)])
    res = np.linalg.lstsq(A, hs, rcond=rcond)
    coef = res[0]
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
    pred = A @ coef
    resid = hs - pred
    rms = float(np.sqrt(np.mean(resid**2)))
    return HeightPlaneCoeffs(a=a, b=b, c=c), {
        "mode": "full_plane",
        "residual_rms_mm": rms,
        "residual_max_mm": float(np.max(np.abs(resid))),
    }


# Минимальный разброс по x/y (мм), чтобы считать ось «живой» для полной плоскости h=a*x+b*y+c.
# Ниже порога все точки считаются на одной линии в XY → b (или a) не идентифицируются из данных.
_SPAN_TOL_MM = 1e-6


def fit_height_plane_robust(
    points: Sequence[tuple[float, float, float]],
) -> tuple[HeightPlaneCoeffs, dict[str, float | str]]:
    """
    Подгонка h = a*x + b*y + c.

    Важно: если **все опорные точки имеют почти одинаковый y_mm** (типично: только верхние
    углы tl/tr у нижнего ряда), то в плоскости XY они лежат на **одной горизонтали** —
    наклон по y **нельзя** оценить по данным, матрица вырождена. Тогда используется
    упрощение **h = a*x + k** с **b = 0** (в коде это mode ``line_in_x``). Это не баг
    подгонки, а отсутствие разброса по y в опорах.

    Чтобы **учитывать Y**, нужны опорные точки с **разным y_mm** (например, добавить
    нижние углы bl/br), как в ``default_reference_points_mm()`` (8 точек).

    Аналогично ``line_in_y`` — все x_mm совпадают (вертикаль в мире мишени).

    Иначе — полная МНК по трём коэффициентам (mode ``full_plane``).
    """
    pts = list(points)
    if len(pts) < 2:
        raise ValueError("Нужно минимум 2 точки.")
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    hs = np.array([p[2] for p in pts], dtype=np.float64)
    span_y = float(np.ptp(ys))
    span_x = float(np.ptp(xs))
    tol = _SPAN_TOL_MM

    # Одна горизонталь в (x,y): h зависит только от x → b=0
    if span_y < tol and span_x >= tol:
        A = np.column_stack([xs, np.ones_like(xs)])
        coef, *_ = np.linalg.lstsq(A, hs, rcond=None)
        a, k = float(coef[0]), float(coef[1])
        coeffs = HeightPlaneCoeffs(a=a, b=0.0, c=k)
        pred = a * xs + k
        resid = hs - pred
        diag = {
            "mode": "line_in_x",
            "span_x_mm": span_x,
            "span_y_mm": span_y,
            "warning": (
                "Все опоры с одним y_mm (разброс по столбцу y в матрице нулевой): "
                "используется h=a*x+c, коэффициент b=0. Чтобы оценить наклон по y, "
                "нужны опорные точки с разным y_mm (например углы bl/br нижнего ряда)."
            ),
            "residual_rms_mm": float(np.sqrt(np.mean(resid**2))),
            "residual_max_mm": float(np.max(np.abs(resid))),
        }
        return coeffs, diag

    # Одна вертикаль в (x,y): h зависит только от y → a=0
    if span_x < tol and span_y >= tol:
        A = np.column_stack([ys, np.ones_like(ys)])
        coef, *_ = np.linalg.lstsq(A, hs, rcond=None)
        b, k = float(coef[0]), float(coef[1])
        coeffs = HeightPlaneCoeffs(a=0.0, b=b, c=k)
        pred = b * ys + k
        resid = hs - pred
        diag = {
            "mode": "line_in_y",
            "span_x_mm": span_x,
            "span_y_mm": span_y,
            "warning": (
                "Все опоры с одним x_mm: используется h=b*y+c, a=0. "
                "Для полной плоскости нужен разброс и по x, и по y."
            ),
            "residual_rms_mm": float(np.sqrt(np.mean(resid**2))),
            "residual_max_mm": float(np.max(np.abs(resid))),
        }
        return coeffs, diag

    if span_x < tol and span_y < tol:
        raise ValueError(
            "Опорные точки почти совпадают в (x_mm, y_mm); нужен разброс по мишени для плоскости h(x,y)."
        )

    if len(pts) < 3:
        raise ValueError("Для полной плоскости h=a*x+b*y+c нужно минимум 3 точки с разбросом по x и y.")
    coeffs, diag = fit_height_plane_lstsq(points)
    return coeffs, diag


# --- Данные пользователя (мм над полу): маркеры BL и BR, все четыре угла каждого квадрата ---

def default_reference_points_mm(
    marker_size_mm: float = MARKER_SIZE_MM,
    gap_mm: float = GAP_MM,
) -> list[tuple[float, float, float]]:
    """(x_mm, y_mm, h_mm) для восьми измеренных углов (BL и BR, tl/tr/bl/br)."""
    return [
        # Нижний левый (BL)
        (*world_corner_mm("BL", "tl", marker_size_mm, gap_mm), 68.15),
        (*world_corner_mm("BL", "tr", marker_size_mm, gap_mm), 68.25),
        (*world_corner_mm("BL", "bl", marker_size_mm, gap_mm), 38.15),
        (*world_corner_mm("BL", "br", marker_size_mm, gap_mm), 38.25),
        # Нижний правый (BR)
        (*world_corner_mm("BR", "tl", marker_size_mm, gap_mm), 68.65),
        (*world_corner_mm("BR", "tr", marker_size_mm, gap_mm), 68.95),
        (*world_corner_mm("BR", "bl", marker_size_mm, gap_mm), 38.85),
        (*world_corner_mm("BR", "br", marker_size_mm, gap_mm), 39.15),
    ]


def run_sanity_checks(
    points: Sequence[tuple[float, float, float]],
    coeffs: HeightPlaneCoeffs,
    diag: dict[str, float | str],
) -> tuple[bool, list[str]]:
    """
    Простые инженерные проверки для текущего набора опор.

    Не «ломают» выполнение, а помогают быстро понять, что fit выглядит правдоподобно
    для данной геометрии (нижний ряд BL/BR, верх/низ маркеров).
    """
    msgs: list[str] = []
    ok = True

    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    hs = np.array([p[2] for p in points], dtype=np.float64)
    span_x = float(np.ptp(xs))
    span_y = float(np.ptp(ys))
    span_h = float(np.ptp(hs))

    mode = str(diag.get("mode", ""))
    if mode != "full_plane":
        ok = False
        msgs.append(f"mode={mode}: ожидался full_plane (проверь разброс опор по x/y).")

    if span_x < 10.0 or span_y < 10.0:
        ok = False
        msgs.append(
            f"малый разброс опор: span_x={span_x:.3f} мм, span_y={span_y:.3f} мм (ожидался заметный)."
        )

    # Для текущих измерений: сильная зависимость по y и слабая по x.
    if not (0.6 <= abs(coeffs.b) <= 1.4):
        ok = False
        msgs.append(f"|b| вне ожидаемого диапазона: b={coeffs.b:.6f} (ожидалось около 1 мм/мм).")
    if not (0.0 <= abs(coeffs.a) <= 0.03):
        ok = False
        msgs.append(f"|a| слишком велико: a={coeffs.a:.6f} (ожидалось порядка тысячных/сотых).")

    # Высоты в опорах должны иметь похожий диапазон после предсказания.
    pred = np.array([coeffs.predict(float(x), float(y)) for x, y, _h in points], dtype=np.float64)
    pred_span_h = float(np.ptp(pred))
    if abs(pred_span_h - span_h) > 5.0:
        ok = False
        msgs.append(
            f"диапазон высот плохо совпал: measured_span={span_h:.3f} мм vs predicted_span={pred_span_h:.3f} мм."
        )

    if ok:
        msgs.append(
            f"sanity ok: mode={mode}, |a|={abs(coeffs.a):.6f}, |b|={abs(coeffs.b):.6f}, "
            f"span_x={span_x:.2f} мм, span_y={span_y:.2f} мм."
        )
    return ok, msgs


def main() -> None:
    pts = default_reference_points_mm()
    print("Опорные точки (x_mm, y_mm, h_mm):")
    for i, p in enumerate(pts, 1):
        print(f"  {i}. ({p[0]:.2f}, {p[1]:.2f}) -> {p[2]:.2f} mm")
    coeffs, diag = fit_height_plane_robust(pts)
    print("\nРежим:", diag.get("mode", "full_plane"))
    if diag.get("warning"):
        print("Внимание:", diag["warning"])
    if diag.get("span_x_mm") is not None and diag.get("span_y_mm") is not None:
        print(f"Разброс опор по x: {diag['span_x_mm']:.4g} мм, по y: {diag['span_y_mm']:.4g} мм")
    print("Коэффициенты h = a*x + b*y + c:")
    print(f"  a = {coeffs.a:.8f}")
    print(f"  b = {coeffs.b:.8f}")
    print(f"  c = {coeffs.c:.8f}")
    print("Диагностика:", {k: v for k, v in diag.items() if k != "mode"})
    ok, check_msgs = run_sanity_checks(pts, coeffs, diag)
    print("\nSanity checks:", "PASS" if ok else "FAIL")
    for msg in check_msgs:
        print("  -", msg)
    # пример: центр между нижними маркерами
    x_t, y_t = (MARKER_SIZE_MM + GAP_MM) / 2, MARKER_SIZE_MM + GAP_MM
    print(f"\nПример: точка ({x_t:.1f}, {y_t:.1f}) мм (центр нижней кромки ряда) -> h = {coeffs.predict(x_t, y_t):.2f} mm")


if __name__ == "__main__":
    main()
