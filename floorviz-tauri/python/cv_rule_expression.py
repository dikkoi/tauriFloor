#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Общий парсер булевых правил по метрикам (без eval).
Используется cv_parquet_evaluate_rule.py и cv_analyze_selected.py.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple, Union

import numpy as np

from cv_parquet_pixel_features import METRIC_TO_COLUMNS

# Каналы R/B в ROI — только live-анализ (нет столбцов в Parquet).
LIVE_ONLY_METRICS = frozenset({"r", "b"})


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
        "r": "r",
        "b": "b",
        "red": "r",
        "blue": "b",
    }
    for k, v in extra.items():
        m[k] = v
    return m


ALIAS_TO_CANONICAL = _alias_map()

HUMAN_LABEL_REPLACEMENTS: List[Tuple[str, str]] = [
    ("G - max(R,B)", "gmaxrb"),
    ("Локальный контраст ExG", "local_contrast_exg"),
    ("Локальный контраст G", "local_contrast_g"),
    ("Нормализованный G", "g_norm"),
    ("Gradient magnitude (Sobel)", "grad_mag"),
    ("Intensity (R+G+B)", "intensity"),
    ("LAB a*", "lab_a"),
    ("HSV Hue", "hue"),
    ("ExG", "exg"),
    ("G (raw)", "g"),
]


def normalize_metric_name(raw: str) -> str:
    s = raw.strip().lower().replace(" ", "_")
    s = s.replace("*", "")
    allowed = set(METRIC_TO_COLUMNS.keys()) | LIVE_ONLY_METRICS
    if s in ALIAS_TO_CANONICAL:
        canon = ALIAS_TO_CANONICAL[s]
        if canon in allowed:
            return canon
        raise ValueError(f"Неизвестная метрика «{raw}». Допустимы: {sorted(allowed)}")
    if s not in ALIAS_TO_CANONICAL and "lab" in s and "a" in s:
        if s in ("laba", "lab_a"):
            return "lab_a"
    if s in allowed:
        return s
    raise ValueError(f"Неизвестная метрика «{raw}». Допустимы: {sorted(allowed)}")


def normalize_human_rule_text(s: str) -> str:
    """IF … AND … ≤/≥ → синтаксис парсера."""
    t = (s or "").strip()
    if not t:
        return ""
    if t.upper().startswith("IF "):
        t = t[3:].strip()
    # UTF-8 «≤»/«≥» (E2 89 A4 / E2 89 A5), ошибочно прочитанные как Windows-1252 → «â‰¤»/«â‰¥».
    t = t.replace("â‰¤", "≤").replace("â‰¥", "≥")
    t = t.replace("≤", "<=").replace("≥", ">=")
    for phrase, repl in HUMAN_LABEL_REPLACEMENTS:
        t = re.sub(re.escape(phrase), repl, t, flags=re.IGNORECASE)
    t = re.sub(r"\bAND\b", "&", t, flags=re.IGNORECASE)
    t = re.sub(r"\bOR\b", "|", t, flags=re.IGNORECASE)
    return t.strip()


AstNode = Union[
    Tuple[str, str, str, float],
    Tuple[str, str, str, str],
    Tuple[str, Any, Any],
]


class ParseError(ValueError):
    def __init__(self, message: str, pos: int = 0) -> None:
        super().__init__(message)
        self.pos = pos


def tokenize(s: str) -> List[Tuple[str, Any, int]]:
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
        if self.peek() == "NUM":
            k3, numv, pos3 = self.advance()
            metric = normalize_metric_name(str(ident))
            return ("cmp", metric, str(opv), float(numv))
        if self.peek() == "IDENT":
            k3, rhs_ident, pos3 = self.advance()
            if k3 != "IDENT":
                raise ParseError(f"Ожидалась вторая метрика у позиции {pos3}", pos3)
            m1 = normalize_metric_name(str(ident))
            m2 = normalize_metric_name(str(rhs_ident))
            return ("cmp_mm", m1, str(opv), m2)
        _, _, pos3 = self.tokens[self.pos]
        raise ParseError(f"Ожидалось число или вторая метрика у позиции {pos3}", pos3)


def parse_rule(rule_text: str) -> AstNode:
    s = (rule_text or "").strip()
    if not s:
        raise ParseError("Пустое правило", 0)
    toks = tokenize(s)
    p = Parser(toks)
    return p.parse()


def parse_rule_with_human_normalize(rule_text: str) -> AstNode:
    s = normalize_human_rule_text(rule_text)
    if not s:
        raise ParseError("Пустое правило", 0)
    return parse_rule(s)


def collect_metrics(ast: AstNode) -> List[str]:
    found: Set[str] = set()

    def walk(node: AstNode) -> None:
        if isinstance(node, tuple) and len(node) >= 1:
            if node[0] == "cmp":
                found.add(str(node[1]))
            elif node[0] == "cmp_mm":
                found.add(str(node[1]))
                found.add(str(node[3]))
            elif node[0] in ("and", "or"):
                walk(node[1])
                walk(node[2])

    walk(ast)
    return sorted(found)


def _cmp_pair(va: np.ndarray, op: str, vb: np.ndarray) -> np.ndarray:
    if op == "<=":
        return va <= vb
    if op == ">=":
        return va >= vb
    if op == "<":
        return va < vb
    if op == ">":
        return va > vb
    if op == "==":
        return va == vb
    if op == "!=":
        return va != vb
    raise ValueError(f"Неизвестный оператор: {op}")


def _cmp_vec(v: np.ndarray, op: str, c: float) -> np.ndarray:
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


def eval_ast_rows(ast: AstNode, X: np.ndarray, col_idx: Dict[str, int]) -> np.ndarray:
    def walk(node: AstNode) -> np.ndarray:
        if not isinstance(node, tuple):
            raise ValueError("Некорректное AST")
        k = node[0]
        if k == "cmp":
            _, metric, op, thr = node
            j = col_idx[str(metric)]
            return _cmp_vec(X[:, j], op, float(thr))
        if k == "cmp_mm":
            _, m1, op, m2 = node
            j1 = col_idx[str(m1)]
            j2 = col_idx[str(m2)]
            return _cmp_pair(X[:, j1], op, X[:, j2])
        if k == "and":
            return walk(node[1]) & walk(node[2])
        if k == "or":
            return walk(node[1]) | walk(node[2])
        raise ValueError(f"Неизвестный узел AST: {k}")

    return walk(ast)


def eval_ast_maps(ast: AstNode, maps: Dict[str, np.ndarray]) -> np.ndarray:
    def walk(node: AstNode) -> np.ndarray:
        if not isinstance(node, tuple):
            raise ValueError("Некорректное AST")
        k = node[0]
        if k == "cmp":
            _, metric, op, thr = node
            mk = str(metric)
            if mk not in maps:
                raise KeyError(f"Нет карты для метрики {mk}")
            return _cmp_vec(maps[mk], op, float(thr))
        if k == "cmp_mm":
            _, m1, op, m2 = node
            a1, a2 = str(m1), str(m2)
            if a1 not in maps or a2 not in maps:
                raise KeyError(f"Нет карты для метрик {a1}, {a2}")
            return _cmp_pair(maps[a1], op, maps[a2])
        if k == "and":
            return walk(node[1]) & walk(node[2])
        if k == "or":
            return walk(node[1]) | walk(node[2])
        raise ValueError(f"Неизвестный узел AST: {k}")

    return walk(ast)


def eval_ast(ast: AstNode, X: np.ndarray, col_idx: Dict[str, int]) -> np.ndarray:
    return eval_ast_rows(ast, X, col_idx)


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
