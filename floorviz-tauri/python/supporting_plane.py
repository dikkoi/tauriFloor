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
                    "Для supporting_plane.py нужны Python-библиотеки numpy и scipy. "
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

    if not isinstance(xs, list) or not isinstance(ys, list) or not isinstance(z_rows, list):
        fail("Ожидались поля xs, ys и z в формате массивов.")
    if len(xs) < 2 or len(ys) < 2:
        fail("Для supporting plane нужно минимум 2 значения X и 2 значения Y.")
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
            points.append((float(x), float(y), z))

    if len(points) < 3:
        fail("Недостаточно валидных точек для построения плоскости.")

    px = np.array([p[0] for p in points], dtype=float)
    py = np.array([p[1] for p in points], dtype=float)
    pz = np.array([p[2] for p in points], dtype=float)

    px_centered = px - center_x
    py_centered = py - center_y
    a_ub = np.column_stack([-px_centered, -py_centered, -np.ones_like(px_centered)])
    b_ub = -pz
    objective = np.array([0.0, 0.0, 1.0], dtype=float)

    result = linprog(
        c=objective,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=[(None, None), (None, None), (None, None)],
        method="highs",
    )

    if not result.success:
        fail(f"LP solver завершился с ошибкой: {result.message}")

    a, b, c_center = [float(v) for v in result.x]
    c = c_center - a * center_x - b * center_y
    plane_z = a * px + b * py + c
    clearances = plane_z - pz

    output = {
        "a": a,
        "b": b,
        "c": c,
        "centerX": center_x,
        "centerY": center_y,
        "centerZ": c_center,
        "pointCount": int(len(points)),
        "minClearance": float(np.min(clearances)),
        "maxClearance": float(np.max(clearances)),
        "meanClearance": float(np.mean(clearances)),
        "touchCount": int(np.sum(np.abs(clearances) <= 1e-6)),
    }
    print(json.dumps(output))


if __name__ == "__main__":
    main()
