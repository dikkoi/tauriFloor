#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оценка пользовательского булева правила по пиксельным метрикам Parquet (laser/bg).
Без eval(): только ограниченная грамматика и numpy.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Set, Tuple, Union

import numpy as np

from cv_parquet_pixel_features import (
    DEFAULT_MAX_SAMPLES_PER_CLASS,
    METRIC_TO_COLUMNS,
    build_xy_from_parquet,
    stratified_train_test_split,
    subsample_xy,
)

# Имена метрик как в METRIC_TO_COLUMNS + синонимы (после нормализации ключа)
def _alias_map() -> Dict[str, str]:
    m: Dict[str, str] = {}
    for key in METRIC_TO_COLUMNS:
        m[key] = key
    extra = {
        "exg": "exg",
        "ex_g": "exg",
        "gmaxrb": "gmaxrb",
        "g_max_rb": "gmaxrb",
        "g-maxrb": "gmaxrb",
        "g": "g",
        "local_contrast_g": "local_contrast_g",
        "local_contrast_exg": "local_contrast_exg",
        "hue": "hue",
        "hsv_hue": "hue",
        "hsv_h": "hue",
        "g_norm": "g_norm",
        "gnorm": "g_norm",
        "lab_a": "lab_a",
        "laba": "lab_a",
        "laba_star": "lab_a",
        "lab_a_star": "lab_a",
        "intensity": "intensity",
        "grad_mag": "grad_mag",
        "gradient_magnitude": "grad_mag",
        "gradmag": "grad_mag",
    }
    for k, v in extra.items():
        m[k] = v
    return m


ALIAS_TO_CANONICAL = _alias_map()


def normalize_metric_name(raw: str) -> str:
    s = raw.strip().lower().replace(" ", "_")
    s = s.replace("*", "")
    if s in ALIAS_TO_CANONICAL:
        return ALIAS_TO_CANONICAL[s]
    # LABa -> laba
    if s not in ALIAS_TO_CANONICAL and "lab" in s and "a" in s:
        if s in ("laba", "lab_a"):
            return "lab_a"
    if s not in METRIC_TO_COLUMNS:
        raise ValueError(f"Неизвестная метрика «{raw}». Допустимы ключи: {sorted(METRIC_TO_COLUMNS.keys())}")
    return s


AstNode = Union[
    Tuple[str, str, str, float],  # cmp: metric, op, threshold
    Tuple[str, Any, Any],  # and / or
]


class ParseError(ValueError):
    def __init__(self, message: str, pos: int = 0) -> None:
        super().__init__(message)
        self.pos = pos


def tokenize(s: str) -> List[Tuple[str, Any, int]]:
    """Список (kind, value, start_pos). kind: LPAREN RPAREN AND OR CMP IDENT NUM EOF"""
    i = 0
    n = len(s)
    out: List[Tuple[str, Any, int]] = []

    def skip_ws() -> None:
        nonlocal i
        while i < n and s[i] in " \t\n\r":
            i += 1

    while True:
        skip_ws()
        if i >= n:
            out.append(("EOF", None, i))
            break
        start = i
        c = s[i]
        if c == "(":
            i += 1
            out.append(("LPAREN", None, start))
            continue
        if c == ")":
            i += 1
            out.append(("RPAREN", None, start))
            continue
        if c == "&":
            i += 1
            out.append(("AND", None, start))
            continue
        if c == "|":
            i += 1
            out.append(("OR", None, start))
            continue
        two = s[i : i + 2]
        if two in ("<=", ">=", "==", "!="):
            i += 2
            out.append(("CMP", two, start))
            continue
        if c in "<>":
            i += 1
            out.append(("CMP", c, start))
            continue
        if c == "-" or c.isdigit() or (c == "." and i + 1 < n and s[i + 1].isdigit()):
            j = i
            if s[j] == "-":
                j += 1
            if j >= n:
                raise ParseError(f"Ожидалось число у позиции {start}", start)
            while j < n and (s[j].isdigit() or s[j] == "."):
                j += 1
            if j == i or (j == i + 1 and s[i] == "-"):
                raise ParseError(f"Неверное число у позиции {start}", start)
            num_s = s[i:j]
            try:
                val = float(num_s) if "." in num_s or "e" in num_s.lower() else float(int(num_s))
            except ValueError as e:
                raise ParseError(f"Не удалось разобрать число «{num_s}»: {e}", start) from e
            i = j
            out.append(("NUM", val, start))
            continue
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            ident = s[i:j]
            i = j
            out.append(("IDENT", ident, start))
            continue
        raise ParseError(f"Неожиданный символ «{c}» у позиции {start}", start)

    return out


class Parser:
    def __init__(self, tokens: List[Tuple[str, Any, int]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str:
        return self.tokens[self.pos][0]

    def advance(self) -> Tuple[str, Any, int]:
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def expect(self, kind: str) -> Tuple[str, Any, int]:
        if self.peek() != kind:
            _, _, p = self.tokens[self.pos]
            raise ParseError(f"Ожидалось {kind}, получено {self.peek()} у позиции {p}", p)
        return self.advance()

    def parse(self) -> AstNode:
        node = self.parse_or()
        if self.peek() != "EOF":
            _, _, p = self.tokens[self.pos]
            raise ParseError(f"Лишний текст после выражения у позиции {p}", p)
        return node

    def parse_or(self) -> AstNode:
        left = self.parse_and()
        while self.peek() == "OR":
            self.advance()
            right = self.parse_and()
            left = ("or", left, right)
        return left

    def parse_and(self) -> AstNode:
        left = self.parse_primary()
        while self.peek() == "AND":
            self.advance()
            right = self.parse_primary()
            left = ("and", left, right)
        return left

    def parse_primary(self) -> AstNode:
        if self.peek() == "LPAREN":
            self.advance()
            inner = self.parse_or()
            self.expect("RPAREN")
            return inner
        return self.parse_comparison()

    def parse_comparison(self) -> AstNode:
        kind, ident, pos = self.advance()
        if kind != "IDENT":
            raise ParseError(f"Ожидался идентификатор метрики у позиции {pos}", pos)
        k2, opv, pos2 = self.advance()
        if k2 != "CMP":
            raise ParseError(f"Ожидался оператор сравнения после метрики у позиции {pos2}", pos2)
        k3, numv, pos3 = self.advance()
        if k3 != "NUM":
            raise ParseError(f"Ожидалось число после оператора у позиции {pos3}", pos3)
        metric = normalize_metric_name(str(ident))
        return ("cmp", metric, str(opv), float(numv))


def parse_rule(rule_text: str) -> AstNode:
    s = (rule_text or "").strip()
    if not s:
        raise ParseError("Пустое правило", 0)
    toks = tokenize(s)
    p = Parser(toks)
    return p.parse()


def collect_metrics(ast: AstNode) -> List[str]:
    found: Set[str] = set()

    def walk(node: AstNode) -> None:
        if isinstance(node, tuple) and len(node) >= 1:
            if node[0] == "cmp":
                found.add(str(node[1]))
            elif node[0] in ("and", "or"):
                walk(node[1])
                walk(node[2])

    walk(ast)
    return sorted(found)


def eval_ast(ast: AstNode, X: np.ndarray, col_idx: Dict[str, int]) -> np.ndarray:
    """Булев массив: True => предсказать класс 1 (лазер)."""

    def cmp_vec(v: np.ndarray, op: str, c: float) -> np.ndarray:
        if op == "<=":
            return v <= c
        if op == ">=":
            return v >= c
        if op == "<":
            return v < c
        if op == ">":
            return v > c
        if op == "==":
            return v == c
        if op == "!=":
            return v != c
        raise ValueError(f"Неизвестный оператор: {op}")

    def walk(node: AstNode) -> np.ndarray:
        if not isinstance(node, tuple):
            raise ValueError("Некорректное AST")
        k = node[0]
        if k == "cmp":
            _, metric, op, thr = node
            j = col_idx[str(metric)]
            return cmp_vec(X[:, j], op, float(thr))
        if k == "and":
            return walk(node[1]) & walk(node[2])
        if k == "or":
            return walk(node[1]) | walk(node[2])
        raise ValueError(f"Неизвестный узел AST: {k}")

    return walk(ast)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """y_true, y_pred: 0/1, pos_label=1."""
    y_t = y_true.astype(np.int32)
    y_p = y_pred.astype(np.int32)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    n = int(y_t.size)
    n_pos = int(np.sum(y_t == 1))
    n_pred_pos = int(np.sum(y_p == 1))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    acc = (tp + tn) / n if n > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": float(prec),
        "recall": float(rec),
        "accuracy": float(acc),
        "f1": float(f1),
        "nSamples": n,
        "nPositive": n_pos,
        "nPredictedPositive": n_pred_pos,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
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


def main() -> int:
    try:
        payload = read_payload()
        run_dir_raw = str(payload.get("runDir") or "").strip()
        if not run_dir_raw:
            raise RuntimeError("runDir is required")
        from pathlib import Path

        run_dir = Path(run_dir_raw)
        parquet_name = str(payload.get("parquetFileName") or "points_analysis.parquet").strip()
        seed = int(payload.get("seed") or 42)
        rule_text = str(payload.get("ruleText") or "")

        max_samples = int(payload.get("maxSamplesPerClass") or DEFAULT_MAX_SAMPLES_PER_CLASS)
        max_samples = max(1000, min(200_000, max_samples))

        eval_split = str(payload.get("evalSplit") or "full").strip().lower()
        if eval_split not in ("full", "test"):
            raise RuntimeError('evalSplit must be "full" or "test"')

        ast = parse_rule(rule_text)
        metrics: List[str] = collect_metrics(ast)
        if not metrics:
            raise RuntimeError("В правиле нет сравнений с метриками.")

        parquet_path = run_dir / parquet_name
        if not parquet_path.is_file():
            raise RuntimeError(f"Parquet not found: {parquet_path}")

        import pandas as pd  # type: ignore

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
            _ = X_tr, y_tr  # same split semantics as tree (stratified 80/20)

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
