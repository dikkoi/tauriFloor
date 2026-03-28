#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оценка пользовательского булева правила по пиксельным метрикам Parquet (laser/bg).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd  # type: ignore

from cv_parquet_pixel_features import (
    DEFAULT_MAX_SAMPLES_PER_CLASS,
    METRIC_TO_COLUMNS,
    build_xy_from_parquet,
    stratified_train_test_split,
    subsample_xy,
)
from cv_rule_expression import (
    ParseError,
    binary_metrics,
    collect_metrics,
    eval_ast,
    parse_rule_with_human_normalize,
)


def read_payload() -> dict:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def write_json_stdout(obj: Any) -> None:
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
        rule_text = str(payload.get("ruleText") or "")

        max_samples = int(payload.get("maxSamplesPerClass") or DEFAULT_MAX_SAMPLES_PER_CLASS)
        max_samples = max(1000, min(200_000, max_samples))

        eval_split = str(payload.get("evalSplit") or "full").strip().lower()
        if eval_split not in ("full", "test"):
            raise RuntimeError('evalSplit must be "full" or "test"')

        ast = parse_rule_with_human_normalize(rule_text)
        metrics: List[str] = collect_metrics(ast)
        if not metrics:
            raise RuntimeError("В правиле нет сравнений с метриками.")
        parquet_keys = set(METRIC_TO_COLUMNS.keys())
        bad = [m for m in metrics if m not in parquet_keys]
        if bad:
            raise RuntimeError(
                "Метрики недоступны в Parquet (только для анализа ROI по видео): "
                + ", ".join(bad)
            )

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            raise RuntimeError(f"Parquet not found: {parquet_path}")

        df = pd.read_parquet(parquet_path)
        if len(df) == 0:
            raise RuntimeError("Parquet пуст: нет строк.")

        X, y, length_mismatch_frames, aligned_rows, skipped_empty = build_xy_from_parquet(df, metrics)
        if X.shape[0] < 2:
            raise RuntimeError(
                f"Слишком мало точек после сборки: {X.shape[0]}. "
                f"alignedRows={aligned_rows}, skippedEmpty={skipped_empty}"
            )

        mask = np.isfinite(X).all(axis=1)
        X = X[mask]
        y = y[mask]
        if X.shape[0] < 2:
            raise RuntimeError("После удаления NaN/Inf слишком мало точек.")

        subsampled = False
        X, y, subsampled = subsample_xy(X, y, max_samples, seed)

        n0 = int(np.sum(y == 0))
        n1 = int(np.sum(y == 1))
        if n0 < 1 or n1 < 1:
            raise RuntimeError("Нужна минимум одна точка каждого класса после прореживания.")

        col_idx = {m: j for j, m in enumerate(metrics)}

        eval_label = eval_split
        if eval_split == "test":
            X_tr, X_te, y_tr, y_te = stratified_train_test_split(X, y, test_size=0.2, random_state=seed)
            X, y = X_te, y_te
            _ = X_tr, y_tr

        pred_bool = eval_ast(ast, X, col_idx)
        y_pred = pred_bool.astype(np.int32)

        stats = binary_metrics(y, y_pred)
        out: Dict[str, Any] = {
            "ok": True,
            "parquetPath": str(parquet_path),
            "metricsUsed": metrics,
            "evalSplit": eval_label,
            "subsampled": subsampled,
            "maxSamplesPerClass": max_samples,
            "lengthMismatchFrames": length_mismatch_frames,
            "alignedRows": aligned_rows,
            "skippedEmptySegments": skipped_empty,
            **stats,
        }
        write_json_stdout(out)
        return 0
    except ParseError as pe:
        write_json_stdout({"ok": False, "error": str(pe), "errorPos": pe.pos})
        return 1
    except Exception as exc:
        write_json_stdout({"ok": False, "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
