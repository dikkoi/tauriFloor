#!/usr/bin/env python3
import json
import math
import sys

try:
    import numpy as np
    from scipy.optimize import linprog
except ModuleNotFoundError as exc:
    print(
        json.dumps(
            {
                "error": (
                    "Для optimal_leveling_plane.py нужны Python-библиотеки numpy и scipy. "
                    f"Не найден модуль: {exc.name}"
                )
            }
        )
    )
    sys.exit(1)


def fail(message: str) -> None:
    print(json.dumps({"error": message}))
    sys.exit(1)


def main() -> None:
    try:
        raw = json.load(sys.stdin)
    except Exception as exc:
        fail(f"Не удалось прочитать JSON из stdin: {exc}")

    xs = raw.get("xs")
    ys = raw.get("ys")
    z_rows = raw.get("z")
    center_x = float(raw.get("centerX", 0.0))
    center_y = float(raw.get("centerY", 0.0))
    tolerance_mm = float(raw.get("toleranceMm", 0.0))
    cut_cost = float(raw.get("cutCost", 1.0))
    fill_cost = float(raw.get("fillCost", 1.0))
    tolerance_mode = str(raw.get("toleranceMode", "symmetric"))
    if tolerance_mode not in ("symmetric", "lower_only"):
        fail(f"Некорректный toleranceMode: {tolerance_mode}")

    if not isinstance(xs, list) or not isinstance(ys, list) or not isinstance(z_rows, list):
        fail("Ожидались поля xs, ys и z в формате массивов.")
    if len(xs) < 2 or len(ys) < 2:
        fail("Для optimal leveling plane нужно минимум 2 значения X и 2 значения Y.")
    if len(z_rows) != len(ys):
        fail("Размер z не совпадает с массивом ys.")

    points = []
    for j, y in enumerate(ys):
        row = z_rows[j]
        if not isinstance(row, list) or len(row) != len(xs):
            fail("Каждая строка z должна совпадать по длине с xs.")
        for i, x in enumerate(xs):
            value = row[i]
            try:
                z = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(z):
                continue
            points.append((j, i, float(x), float(y), z))

    if len(points) < 3:
        fail("Недостаточно валидных точек для оптимальной плоскости.")

    n = len(points)
    px = np.array([point[2] for point in points], dtype=float)
    py = np.array([point[3] for point in points], dtype=float)
    pz = np.array([point[4] for point in points], dtype=float)

    px_centered = px - center_x
    py_centered = py - center_y

    var_count = 3 + n + n
    objective = np.zeros(var_count, dtype=float)
    # LP first n vars = positive when point BELOW plane (add material) -> fill.
    # LP second n vars = positive when point ABOVE plane (remove material) -> cut.
    # So we assign costs and outputs accordingly (fixes inverted cost behaviour).
    objective[3 : 3 + n] = fill_cost
    objective[3 + n :] = cut_cost

    a_ub = np.zeros((2 * n, var_count), dtype=float)
    b_ub = np.zeros(2 * n, dtype=float)

    for idx in range(n):
        a_ub[2 * idx, 0] = -px_centered[idx]
        a_ub[2 * idx, 1] = -py_centered[idx]
        a_ub[2 * idx, 2] = -1.0
        a_ub[2 * idx, 3 + idx] = -1.0
        a_ub[2 * idx, 3 + n + idx] = 1.0
        # lower_only keeps corrected surface at or below plane: residual <= 0.
        upper_tolerance = tolerance_mm if tolerance_mode == "symmetric" else 0.0
        b_ub[2 * idx] = upper_tolerance - pz[idx]

        a_ub[2 * idx + 1, 0] = px_centered[idx]
        a_ub[2 * idx + 1, 1] = py_centered[idx]
        a_ub[2 * idx + 1, 2] = 1.0
        a_ub[2 * idx + 1, 3 + idx] = 1.0
        a_ub[2 * idx + 1, 3 + n + idx] = -1.0
        b_ub[2 * idx + 1] = tolerance_mm + pz[idx]

    bounds = [(None, None), (None, None), (None, None)] + [(0.0, None)] * (2 * n)
    result = linprog(c=objective, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if not result.success:
        fail(f"LP solver завершился с ошибкой: {result.message}")

    a = float(result.x[0])
    b = float(result.x[1])
    c_center = float(result.x[2])
    c = c_center - a * center_x - b * center_y

    lp_first_n = np.maximum(0.0, result.x[3 : 3 + n])
    lp_second_n = np.maximum(0.0, result.x[3 + n : 3 + 2 * n])
    # Map LP vars to semantics: cut = remove (above plane), fill = add (below plane).
    cuts = lp_second_n
    fills = lp_first_n

    cut_grid = [[None for _ in xs] for _ in ys]
    fill_grid = [[None for _ in xs] for _ in ys]
    for idx, point in enumerate(points):
        j, i = point[0], point[1]
        cut_value = float(cuts[idx])
        fill_value = float(fills[idx])
        cut_grid[j][i] = cut_value if cut_value > 1e-9 else 0.0
        fill_grid[j][i] = fill_value if fill_value > 1e-9 else 0.0

    output = {
        "a": a,
        "b": b,
        "c": c,
        "centerX": center_x,
        "centerY": center_y,
        "centerZ": c_center,
        "pointCount": n,
        "toleranceMm": tolerance_mm,
        "toleranceMode": tolerance_mode,
        "cutCost": cut_cost,
        "fillCost": fill_cost,
        "objectiveCost": float(np.sum(cuts) * cut_cost + np.sum(fills) * fill_cost),
        "totalCutMm": float(np.sum(cuts)),
        "totalFillMm": float(np.sum(fills)),
        "maxCutMm": float(np.max(cuts)) if cuts.size else 0.0,
        "maxFillMm": float(np.max(fills)) if fills.size else 0.0,
        "cutGridMm": cut_grid,
        "fillGridMm": fill_grid,
    }
    print(json.dumps(output))


if __name__ == "__main__":
    main()
