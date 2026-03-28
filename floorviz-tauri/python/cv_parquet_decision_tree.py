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

DEFAULT_MAX_SAMPLES_PER_CLASS = 50_000


def read_payload() -> dict:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def parse_list_values(series_values) -> np.ndarray:
    if not isinstance(series_values, list):
        return np.array([], dtype=object)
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


def write_json_stdout(obj: Any) -> None:
    b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(b)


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
        for class_idx, prefix in enumerate((laser_prefix, "bg_")):
            arrays = []
            for (lc, bc), m in zip(cols_per_metric, metrics):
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
                    f"dist_batch: length mismatch frame={fi} class={prefix[:-1]} "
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
