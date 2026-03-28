#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Decision Tree (laser vs background) по пиксельным метрикам из Parquet.
Требуется: pip install scikit-learn pandas pyarrow numpy
"""
from __future__ import annotations

import json
import math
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

_MODES = ("precision", "balanced", "coverage", "pareto")

# Diversity: min Euclidean distance in (P,R) unit square between selected rules
_DIVERSITY_MIN_DIST_PR = 0.04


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


def compute_eps_by_metric(X: np.ndarray, feature_names: Sequence[str]) -> Dict[str, float]:
    """eps_j = 1e-6 * (max - min) по колонке; при нулевом диапазоне — малая константа."""
    eps: Dict[str, float] = {}
    for j, name in enumerate(feature_names):
        col = X[:, j]
        lo = float(np.nanmin(col))
        hi = float(np.nanmax(col))
        span = hi - lo
        if not math.isfinite(span) or span <= 0:
            span = max(abs(lo), abs(hi), 1.0)
        eps[name] = 1e-6 * span
    return eps


def normalize_conditions(
    conditions: List[Dict[str, Any]],
    eps_by_metric: Dict[str, float],
) -> Optional[List[Dict[str, Any]]]:
    """Схлопывание по метрике: max для >, min для <=. None если интервал несовместим."""
    from collections import defaultdict

    lows: Dict[str, List[float]] = defaultdict(list)
    highs: Dict[str, List[float]] = defaultdict(list)
    for c in conditions:
        m = str(c["metric"])
        t = float(c["threshold"])
        if c["op"] == ">":
            lows[m].append(t)
        else:
            highs[m].append(t)

    metrics = sorted(set(lows.keys()) | set(highs.keys()))
    out: List[Dict[str, Any]] = []
    for m in metrics:
        eps = eps_by_metric.get(m, 1e-9)
        lo = max(lows[m]) if lows[m] else None
        hi = min(highs[m]) if highs[m] else None
        if lo is not None and hi is not None:
            if lo > hi:
                return None
            out.append({"metric": m, "op": ">", "threshold": lo})
            out.append({"metric": m, "op": "<=", "threshold": hi})
        elif lo is not None:
            out.append({"metric": m, "op": ">", "threshold": lo})
        else:
            out.append({"metric": m, "op": "<=", "threshold": hi})
    out.sort(key=lambda x: (x["metric"], x["op"], x["threshold"]))
    return out


def f1_score_pr(prec: float, rec: float) -> float:
    s = prec + rec
    if s <= 0:
        return 0.0
    return 2.0 * prec * rec / s


def tie_break_key(
    prec: float, rec: float, score: float, n_cond: int
) -> Tuple[float, float, float, float, int]:
    """Сортировка по убыванию качества: (score, prec, rec, -n_cond)."""
    return (score, prec, rec, -n_cond)


def pareto_non_dominated(
    items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Правило A доминирует B если P_A >= P_B и R_A >= R_B и хотя бы одно строгое."""
    out: List[Dict[str, Any]] = []
    for i, a in enumerate(items):
        pa, ra = float(a["leafPrecision"]), float(a["leafRecall"])
        dominated = False
        for j, b in enumerate(items):
            if i == j:
                continue
            pb, rb = float(b["leafPrecision"]), float(b["leafRecall"])
            if pb >= pa and rb >= ra and (pb > pa or rb > ra):
                dominated = True
                break
        if not dominated:
            out.append(a)
    return out


def euclidean_pr(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    pa, ra = float(a["leafPrecision"]), float(a["leafRecall"])
    pb, rb = float(b["leafPrecision"]), float(b["leafRecall"])
    return math.hypot(pa - pb, ra - rb)


def pareto_max_distance_thinning(
    frontier: List[Dict[str, Any]], max_k: int
) -> List[Dict[str, Any]]:
    """Жадный выбор до max_k точек с максимумом min-расстояния до уже выбранных в (P,R)."""
    if not frontier:
        return []
    if len(frontier) <= max_k:
        return sorted(
            frontier,
            key=lambda r: (-float(r["leafPrecision"]), -float(r["leafRecall"])),
        )
    F = sorted(
        frontier,
        key=lambda r: (float(r["leafRecall"]), float(r["leafPrecision"])),
    )
    n = len(F)
    sel_idx: List[int] = [0, n - 1] if n > 1 else [0]
    sel_set = set(sel_idx)
    while len(sel_set) < max_k:
        best_i: Optional[int] = None
        best_key: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
        for i in range(n):
            if i in sel_set:
                continue
            r = F[i]
            min_d = min(euclidean_pr(r, F[j]) for j in sel_set)
            key = (min_d, float(r["leafRecall"]), float(r["leafPrecision"]))
            if best_i is None or key > best_key:
                best_key = key
                best_i = i
        if best_i is None:
            break
        sel_set.add(best_i)
    out = [F[i] for i in sorted(sel_set)]
    out.sort(key=lambda r: (-float(r["leafPrecision"]), -float(r["leafRecall"])))
    return out[:max_k]


def conditions_fingerprint(
    conds: List[Dict[str, Any]], eps_by_metric: Dict[str, float]
) -> Tuple[Any, ...]:
    """Канонический ключ для dedupe."""
    parts = []
    for c in sorted(conds, key=lambda x: (x["metric"], x["op"], x["threshold"])):
        m = c["metric"]
        eps = eps_by_metric.get(m, 1e-9)
        t = float(c["threshold"])
        q = round(t / max(eps, 1e-15))
        parts.append((m, c["op"], q))
    return tuple(parts)


def conditions_similar(
    a: List[Dict[str, Any]],
    b: List[Dict[str, Any]],
    eps_by_metric: Dict[str, float],
) -> bool:
    """Похожие, если те же метрики/операторы и |Δt| мало относительно eps метрики."""
    if len(a) != len(b):
        return False
    sa = sorted(a, key=lambda x: (x["metric"], x["op"]))
    sb = sorted(b, key=lambda x: (x["metric"], x["op"]))
    for ca, cb in zip(sa, sb):
        if ca["metric"] != cb["metric"] or ca["op"] != cb["op"]:
            return False
        m = ca["metric"]
        thr_eps = max(eps_by_metric.get(m, 1e-9) * 100.0, 1e-8)
        if abs(float(ca["threshold"]) - float(cb["threshold"])) > thr_eps:
            return False
    return True


def dedupe_after_mode(
    ranked: List[Dict[str, Any]], eps_by_metric: Dict[str, float]
) -> List[Dict[str, Any]]:
    """Оставляем первое вхождение (лучший ранг); схлопываем похожие с тем же fingerprint или similar."""
    seen_fp: set = set()
    out: List[Dict[str, Any]] = []
    for r in ranked:
        conds = r["conditions"]
        fp = conditions_fingerprint(conds, eps_by_metric)
        if fp in seen_fp:
            continue
        dup = False
        for o in out:
            if conditions_similar(conds, o["conditions"], eps_by_metric):
                dup = True
                break
        if dup:
            continue
        seen_fp.add(fp)
        out.append(r)
    return out


def diversity_select(
    ranked: List[Dict[str, Any]], max_rules: int, min_dist: float = _DIVERSITY_MIN_DIST_PR
) -> List[Dict[str, Any]]:
    """Жадно: следующее правило только если min расстояние в (P,R) до уже взятых >= min_dist."""
    out: List[Dict[str, Any]] = []
    for r in ranked:
        if len(out) >= max_rules:
            break
        if not out:
            out.append(r)
            continue
        dmin = min(euclidean_pr(r, s) for s in out)
        if dmin >= min_dist:
            out.append(r)
    return out


def primary_metric(conds: List[Dict[str, Any]]) -> str:
    """Первая метрика в лексикографическом порядке."""
    if not conds:
        return ""
    return str(sorted({c["metric"] for c in conds})[0])


def apply_per_metric_cap(rules: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    """Не больше cap правил на одну primary_metric."""
    counts: Dict[str, int] = {}
    out: List[Dict[str, Any]] = []
    for r in rules:
        pm = primary_metric(r["conditions"])
        c = counts.get(pm, 0)
        if c >= cap:
            continue
        counts[pm] = c + 1
        out.append(r)
    return out


def collect_laser_leaf_rules(
    clf: Any,
    feature_names: Sequence[str],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    min_leaf_precision: float,
    min_leaf_support: int,
    max_rules: int,
    rule_selection_mode: str,
    min_precision_req: Optional[float],
    min_recall_req: Optional[float],
    baseline_filter: bool,
    model_precision: float,
    model_recall: float,
) -> Tuple[List[Dict[str, Any]], int]:
    tree_ = clf.tree_
    parents = build_parent_map(tree_)
    leaf_ids = clf.apply(X_test)
    n_pos_total = int(np.sum(y_test == 1))
    value = tree_.value
    children_left = tree_.children_left

    eps_by_metric = compute_eps_by_metric(X_train, feature_names)

    mode = rule_selection_mode.strip().lower()
    if mode not in _MODES:
        mode = "balanced"

    raw_candidates: List[Dict[str, Any]] = []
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
        raw_conds = conditions_for_path(tree_, path_nodes, feature_names)
        norm = normalize_conditions(raw_conds, eps_by_metric)
        if norm is None:
            dropped += 1
            continue
        text = path_conditions_to_text(norm, feature_names)
        f1 = f1_score_pr(prec, rec)
        cov_score = prec * rec
        raw_candidates.append(
            {
                "leafPrecision": prec,
                "leafRecall": rec,
                "support": support,
                "conditions": norm,
                "text": text,
                "f1": f1,
                "coverageScore": cov_score,
            }
        )

    mp = min_precision_req
    mr = min_recall_req
    filtered: List[Dict[str, Any]] = []
    for r in raw_candidates:
        if mp is not None and r["leafPrecision"] < mp:
            continue
        if mr is not None and r["leafRecall"] < mr:
            continue
        if baseline_filter and r["leafPrecision"] < model_precision and r["leafRecall"] < model_recall:
            continue
        filtered.append(r)

    if mode == "precision":

        def sort_key(r: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
            p, rec = float(r["leafPrecision"]), float(r["leafRecall"])
            sc = p
            n = len(r["conditions"])
            return tie_break_key(p, rec, sc, n)

        ranked = sorted(filtered, key=sort_key, reverse=True)
        expl = "ranked by precision"
        score_field = "leafPrecision"
    elif mode == "balanced":

        def sort_key_b(r: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
            p, rec = float(r["leafPrecision"]), float(r["leafRecall"])
            sc = float(r["f1"])
            n = len(r["conditions"])
            return tie_break_key(p, rec, sc, n)

        ranked = sorted(filtered, key=sort_key_b, reverse=True)
        expl = "ranked by F1"
        score_field = "f1"
    elif mode == "coverage":

        def sort_key_c(r: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
            p, rec = float(r["leafPrecision"]), float(r["leafRecall"])
            sc = float(r["coverageScore"])
            n = len(r["conditions"])
            return tie_break_key(p, rec, sc, n)

        ranked = sorted(filtered, key=sort_key_c, reverse=True)
        expl = "ranked by recall × precision"
        score_field = "coverageScore"
    else:
        frontier = pareto_non_dominated(filtered)
        ranked = pareto_max_distance_thinning(frontier, max(max_rules * 2, max_rules))
        expl = "Pareto frontier (non-dominated in precision/recall), thinned by max-distance"
        score_field = "pareto"

    ranked = dedupe_after_mode(ranked, eps_by_metric)

    if mode != "pareto":
        ranked = ranked[: max_rules * 4]
        ranked = diversity_select(ranked, max_rules)
    ranked = apply_per_metric_cap(ranked, 2)

    final_slice = ranked[:max_rules]
    rules_out: List[Dict[str, Any]] = []
    for i, r in enumerate(final_slice, start=1):
        p, rec = float(r["leafPrecision"]), float(r["leafRecall"])
        sup = int(r["support"])
        if mode == "pareto":
            score_val = None
        elif score_field == "f1":
            score_val = float(r["f1"])
        elif score_field == "coverageScore":
            score_val = float(r["coverageScore"])
        else:
            score_val = p

        row: Dict[str, Any] = {
            "ruleIndex": i,
            "text": r["text"],
            "conditions": r["conditions"],
            "leafPrecision": p,
            "leafRecall": rec,
            "support": sup,
            "mode": mode,
            "rankingExplanation": expl,
            "scoreBreakdown": {
                "precision": p,
                "recall": rec,
                "support": sup,
            },
        }
        if score_val is not None:
            row["score"] = score_val
        rules_out.append(row)

    extra_not_shown = max(0, len(filtered) - len(final_slice))
    rules_dropped_count = dropped + extra_not_shown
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

        rule_mode = str(payload.get("ruleSelectionMode") or "balanced").strip().lower()
        if rule_mode not in _MODES:
            rule_mode = "balanced"

        min_prec_payload = payload.get("minPrecision")
        min_rec_payload = payload.get("minRecall")
        min_precision_req = float(min_prec_payload) if min_prec_payload is not None else None
        min_recall_req = float(min_rec_payload) if min_rec_payload is not None else None

        baseline_filter = bool(payload.get("baselineFilter") or False)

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

        rules, rules_dropped = collect_laser_leaf_rules(
            clf,
            metrics,
            X_train,
            X_test,
            y_test,
            min_leaf_prec,
            min_leaf_sup,
            max_rules,
            rule_mode,
            min_precision_req,
            min_recall_req,
            baseline_filter,
            prec,
            rec,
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
            "ruleSelectionMode": rule_mode,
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
