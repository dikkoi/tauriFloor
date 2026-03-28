#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Decision Tree (laser vs background) по пиксельным метрикам из Parquet.
Требуется: pip install scikit-learn pandas pyarrow numpy
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cv_parquet_pixel_features import (
    DEFAULT_MAX_SAMPLES_PER_CLASS,
    METRIC_TO_COLUMNS,
    build_xy_from_parquet,
    subsample_xy,
)

METRIC_LABELS = {
    "exg": "ExG",
    "gmaxrb": "G - max(R,B)",
    "g": "G (raw)",
    "local_contrast_g": "Локальный контраст G",
    "local_contrast_exg": "Локальный контраст ExG",
    "hue": "HSV Hue",
    "g_norm": "Нормализованный G",
    "lab_a": "LAB a*",
    "intensity": "Intensity (R+G+B)",
    "grad_mag": "Gradient magnitude (Sobel)",
}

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


def path_conditions_to_text(
    conditions: List[Dict[str, Any]], metric_keys: Sequence[str]
) -> str:
    parts = []
    for c in conditions:
        mk = c["metric"]
        op = c["op"]
        thr = float(c["threshold"])
        label = METRIC_LABELS.get(mk, mk)
        if op == "<=":
            parts.append(f"{label} ≤ {thr:g}")
        else:
            parts.append(f"{label} > {thr:g}")
    if not parts:
        return "TRUE"
    return " AND ".join(parts)


def build_parent_map(tree_) -> Dict[int, int]:
    parents: Dict[int, int] = {}
    for p in range(tree_.node_count):
        cl = tree_.children_left[p]
        cr = tree_.children_right[p]
        if cl >= 0:
            parents[cl] = p
        if cr >= 0:
            parents[cr] = p
    return parents


def path_from_root_to_node(tree_, node: int, parents: Dict[int, int]) -> List[int]:
    """Узлы от корня 0 до node включительно."""
    chain: List[int] = []
    cur = node
    while True:
        chain.append(cur)
        if cur == 0:
            break
        cur = parents.get(cur, -1)
        if cur < 0:
            break
    chain.reverse()
    return chain


def conditions_for_path(
    tree_,
    path_nodes: Sequence[int],
    feature_names: Sequence[str],
) -> List[Dict[str, Any]]:
    """path_nodes: root ... leaf; добавляем условие на каждом ребре."""
    children_left = tree_.children_left
    children_right = tree_.children_right
    feature = tree_.feature
    threshold = tree_.threshold
    conditions: List[Dict[str, Any]] = []
    for i in range(len(path_nodes) - 1):
        parent = path_nodes[i]
        child = path_nodes[i + 1]
        fi = int(feature[parent])
        if fi < 0:
            continue
        thr = float(threshold[parent])
        mk = feature_names[fi]
        if child == children_left[parent]:
            conditions.append({"metric": mk, "op": "<=", "threshold": thr})
        else:
            conditions.append({"metric": mk, "op": ">", "threshold": thr})
    return conditions


def collect_laser_leaf_rules_fixed(
    clf: Any,
    feature_names: Sequence[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    min_leaf_precision: float,
    min_leaf_support: int,
    max_rules: int,
) -> Tuple[List[Dict[str, Any]], int]:
    tree_ = clf.tree_
    parents = build_parent_map(tree_)
    leaf_ids = clf.apply(X_test)
    n_pos_total = int(np.sum(y_test == 1))
    value = tree_.value
    children_left = tree_.children_left

    candidates: List[Dict[str, Any]] = []
    dropped = 0

    unique_leaves = np.unique(leaf_ids)
    for leaf in unique_leaves:
        node = int(leaf)
        if children_left[node] != -1:
            continue
        counts = value[node].ravel()
        pred = int(np.argmax(counts))
        if pred != 1:
            continue

        mask = leaf_ids == leaf
        support = int(np.sum(mask))
        tp = int(np.sum((y_test == 1) & mask))
        fp = int(np.sum((y_test == 0) & mask))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(n_pos_total, 1)

        if prec < min_leaf_precision or support < min_leaf_support:
            dropped += 1
            continue

        path_nodes = path_from_root_to_node(tree_, node, parents)
        conditions = conditions_for_path(tree_, path_nodes, feature_names)
        text = path_conditions_to_text(conditions, feature_names)
        candidates.append(
            {
                "leafPrecision": prec,
                "leafRecall": rec,
                "support": support,
                "conditions": conditions,
                "text": text,
            }
        )

    candidates.sort(key=lambda r: (-r["leafPrecision"], -r["support"]))
    kept = candidates[:max_rules]
    rules_out: List[Dict[str, Any]] = []
    for i, r in enumerate(kept, start=1):
        rules_out.append(
            {
                "ruleIndex": i,
                "text": r["text"],
                "conditions": r["conditions"],
                "leafPrecision": float(r["leafPrecision"]),
                "leafRecall": float(r["leafRecall"]),
                "support": int(r["support"]),
            }
        )
    extra_dropped = len(candidates) - len(kept)
    rules_dropped_count = dropped + extra_dropped
    return rules_out, rules_dropped_count


def main() -> int:
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from sklearn.tree import DecisionTreeClassifier
    except ImportError as e:
        write_json_stdout(
            {
                "ok": False,
                "error": f"Нужен scikit-learn: pip install scikit-learn ({e})",
            }
        )
        return 1

    try:
        payload = read_payload()
        run_dir_raw = str(payload.get("runDir") or "").strip()
        if not run_dir_raw:
            raise RuntimeError("runDir is required")
        run_dir = Path(run_dir_raw)
        parquet_name = str(payload.get("parquetFileName") or "points_analysis.parquet").strip()
        seed = int(payload.get("seed") or 42)

        metrics_raw = payload.get("metrics") or []
        if not isinstance(metrics_raw, list) or len(metrics_raw) < 2:
            raise RuntimeError("Нужно минимум 2 метрики в metrics[]")

        metrics = [str(m).strip().lower() for m in metrics_raw]
        for m in metrics:
            if m not in METRIC_TO_COLUMNS:
                raise RuntimeError(f"Неподдерживаемая метрика: {m}")

        max_depth_raw = int(payload.get("maxDepth") or 3)
        max_depth_used = max(2, min(4, max_depth_raw))

        min_sl = int(payload.get("minSamplesLeaf") or 100)
        min_sl = max(1, min_sl)

        max_samples = int(payload.get("maxSamplesPerClass") or DEFAULT_MAX_SAMPLES_PER_CLASS)
        max_samples = max(1000, min(200_000, max_samples))

        cw = str(payload.get("classWeight") or "none").strip().lower()
        class_weight: Optional[str] = "balanced" if cw == "balanced" else None

        min_leaf_prec = float(payload.get("minLeafPrecision") or 0.9)
        min_leaf_sup = int(payload.get("minLeafSupport") or 50)
        max_rules = int(payload.get("maxRules") or 5)
        max_rules = max(1, min(50, max_rules))

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            raise RuntimeError(f"Parquet not found: {parquet_path}")

        import pandas as pd  # type: ignore

        df = pd.read_parquet(parquet_path)
        if len(df) == 0:
            raise RuntimeError("Parquet пуст: нет строк.")

        X, y, length_mismatch_frames, aligned_rows, skipped_empty = build_xy_from_parquet(df, metrics)
        if X.shape[0] < 10:
            raise RuntimeError(
                f"Слишком мало точек после сборки: {X.shape[0]} (нужно ≥ 10). "
                f"alignedRows={aligned_rows}, skippedEmpty={skipped_empty}"
            )

        mask = np.isfinite(X).all(axis=1)
        X = X[mask]
        y = y[mask]
        if X.shape[0] < 10:
            raise RuntimeError("После удаления NaN/Inf слишком мало точек.")

        subsampled = False
        X, y, subsampled = subsample_xy(X, y, max_samples, seed)

        n0 = int(np.sum(y == 0))
        n1 = int(np.sum(y == 1))
        if n0 < 2 or n1 < 2:
            raise RuntimeError("Нужно минимум 2 точки каждого класса после прореживания.")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )

        # не больше половины train (sklearn и здравый смысл)
        min_sl_eff = min(min_sl, max(1, len(y_train) // 2))
        clf = DecisionTreeClassifier(
            max_depth=max_depth_used,
            min_samples_leaf=min_sl_eff,
            random_state=seed,
            class_weight=class_weight,
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))

        rules, rules_dropped = collect_laser_leaf_rules_fixed(
            clf,
            metrics,
            X_test,
            y_test,
            min_leaf_prec,
            min_leaf_sup,
            max_rules,
        )

        out = {
            "ok": True,
            "parquetPath": str(parquet_path),
            "metrics": metrics,
            "maxDepthUsed": max_depth_used,
            "minSamplesLeafUsed": min_sl_eff,
            "classWeight": "balanced" if class_weight else "none",
            "nTrain": int(X_train.shape[0]),
            "nTest": int(X_test.shape[0]),
            "evalSplit": "test",
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "lengthMismatchFrames": length_mismatch_frames,
            "alignedRows": aligned_rows,
            "skippedEmptySegments": skipped_empty,
            "subsampled": subsampled,
            "maxSamplesPerClass": max_samples,
            "rules": rules,
            "rulesDroppedCount": rules_dropped,
        }
        write_json_stdout(out)
        return 0
    except Exception as exc:
        write_json_stdout({"ok": False, "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
