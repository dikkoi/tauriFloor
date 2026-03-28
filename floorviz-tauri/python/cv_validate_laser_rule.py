#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stdin JSON: { ruleText, fallbackRuleText? }. stdout JSON: ok | error."""
from __future__ import annotations

import json
import sys


def main() -> int:
    raw = sys.stdin.read() if sys.stdin and not sys.stdin.isatty() else ""
    p = json.loads(raw) if raw.strip() else {}
    primary = str(p.get("ruleText") or "").strip()
    fb = str(p.get("fallbackRuleText") or "").strip()

    errors: list[str] = []

    def check(label: str, t: str) -> None:
        if not t:
            return
        try:
            from cv_rule_expression import collect_metrics, parse_rule_with_human_normalize

            ast = parse_rule_with_human_normalize(t)
            collect_metrics(ast)
        except Exception as e:
            errors.append(f"{label}: {e}")

    check("primary", primary)
    check("fallback", fb)

    if errors:
        sys.stdout.write(
            json.dumps({"ok": False, "error": "; ".join(errors)}, ensure_ascii=True)
        )
        return 1
    sys.stdout.write(json.dumps({"ok": True}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
