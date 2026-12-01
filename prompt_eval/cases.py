"""Carga de casos de prueba en YAML.

Formato de suite:

```yaml
suite: mi-suite
version: 1
cases:
  - id: saludo-01
    description: "Responde en español"
    input: "Hello, how are you?"
    checks:
      - type: regex
        pattern: "(?i)hola"
      - type: llm_judge
        rubric:
          - criterion: "Responde en español"
            weight: 1.0
            score_5: "Todo en español correcto"
            score_1: "Responde en otro idioma"
        threshold: 0.7
  - id: exact-01
    input: "2+2"
    checks:
      - type: exact
        expected: "4"
```
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Check:
    type: str
    config: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0


@dataclass
class TestCase:
    id: str
    input: str
    description: str = ""
    checks: list[Check] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Suite:
    name: str
    cases: list[TestCase]
    version: int = 1


def _parse_check(raw: dict[str, Any]) -> Check:
    raw = dict(raw)
    ctype = raw.pop("type", None)
    if not ctype:
        raise ValueError(f"Check sin 'type': {raw}")
    weight = float(raw.pop("weight", 1.0))
    return Check(type=str(ctype), config=raw, weight=weight)


def _parse_case(raw: dict[str, Any]) -> TestCase:
    cid = raw.get("id")
    if not cid:
        raise ValueError(f"Caso sin 'id': {raw}")
    if "input" not in raw:
        raise ValueError(f"Caso '{cid}' sin 'input'")
    inp = raw["input"]
    # Permitir input como dict (p. ej. variables de plantilla) -> se serializa.
    if not isinstance(inp, str):
        import json
        inp = json.dumps(inp, ensure_ascii=False)

    checks: list[Check] = [ _parse_check(c) for c in raw.get("checks", []) ]

    # Azúcar sintáctico: `expected` a nivel de caso -> check exacto.
    # Y `pattern` -> check regex. `criteria`/`rubric` -> llm_judge.
    if "expected" in raw and not any(c.type == "exact" for c in checks):
        checks.append(Check(type="exact", config={"expected": str(raw["expected"])}))
    if "pattern" in raw and not any(c.type == "regex" for c in checks):
        checks.append(Check(type="regex", config={"pattern": str(raw["pattern"])}))
    rubric = raw.get("rubric") or raw.get("criteria")
    if rubric is not None and not any(c.type in ("llm_judge", "judge") for c in checks):
        cfg: dict[str, Any] = {"rubric": rubric}
        if "threshold" in raw:
            cfg["threshold"] = raw["threshold"]
        checks.append(Check(type="llm_judge", config=cfg))

    if not checks:
        raise ValueError(f"Caso '{cid}' sin checks ni expected/pattern/rubric")

    meta = {k: v for k, v in raw.items()
            if k not in ("id", "input", "description", "checks",
                         "expected", "pattern", "rubric", "criteria", "threshold")}
    return TestCase(id=str(cid), input=inp,
                    description=str(raw.get("description", "")),
                    checks=checks, metadata=meta)


def load_suite(path: str | Path) -> Suite:
    """Carga y valida una suite YAML."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "cases" not in data:
        raise ValueError(f"{path}: se esperaba un mapping con clave 'cases'")
    cases = [_parse_case(c) for c in data["cases"]]
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"IDs de caso duplicados: {dupes}")
    return Suite(name=str(data.get("suite", path.stem)),
                 cases=cases,
                 version=int(data.get("version", 1)))
