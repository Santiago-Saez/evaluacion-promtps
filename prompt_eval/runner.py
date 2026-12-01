"""Ejecuta la misma suite contra varios prompts x varios modelos."""
from __future__ import annotations

import datetime as _dt
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .cache import DiskCache, cache_key
from .cases import Suite
from .evaluators import evaluate
from .models import BaseModel, LLMJudge, RuleJudge


@dataclass
class PromptVersion:
    id: str
    template: str  # usa {input} como placeholder de la entrada del caso
    system: str = ""


@dataclass
class CheckOutcome:
    type: str
    passed: bool
    score: float
    details: str
    weight: float


@dataclass
class CaseResult:
    case_id: str
    prompt_id: str
    model_id: str
    output: str
    score: float  # media ponderada de checks
    passed: bool  # todos los checks pasan
    checks: list[CheckOutcome] = field(default_factory=list)
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cached: bool = False


def load_prompts(path: str | Path) -> tuple[list[PromptVersion], list[dict[str, Any]], dict[str, Any]]:
    """Lee prompts.yaml -> (prompts, models_cfg, judge_cfg)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    prompts = [PromptVersion(id=str(p["id"]), template=str(p["template"]),
                             system=str(p.get("system", "")))
               for p in data.get("prompts", [])]
    if not prompts:
        raise ValueError("prompts.yaml sin 'prompts'")
    return prompts, list(data.get("models", [])), dict(data.get("judge", {}))


def build_judge(judge_cfg: dict[str, Any], models: dict[str, BaseModel]):
    """Config juez: {model: <id>, rule_based: true} o ausente -> None."""
    if not judge_cfg:
        return None
    if judge_cfg.get("rule_based"):
        return RuleJudge()
    mid = judge_cfg.get("model")
    if not mid:
        return RuleJudge()
    if mid not in models:
        raise ValueError(f"judge.model '{mid}' no está en models")
    return LLMJudge(model=models[mid],
                    template=str(judge_cfg.get("template", LLMJudge.template)))


def run_suite(suite: Suite, prompts: list[PromptVersion],
              models: dict[str, BaseModel], judge=None,
              cache: DiskCache | None = None,
              judge_cache: DiskCache | None = None) -> dict[str, Any]:
    """Matriz completa prompts x modelos x casos. Devuelve dict serializable."""
    results: list[CaseResult] = []
    for pv in prompts:
        for model_id, model in models.items():
            for case in suite.cases:
                user = pv.template.replace("{input}", case.input)
                key = cache_key(model.id, pv.id, pv.system, user) if cache else None
                cached_out = cache.get(key) if cache and key else None
                if cached_out is not None:
                    text = cached_out["text"]
                    tin, tout = cached_out["tokens_in"], cached_out["tokens_out"]
                    lat, was_cached = cached_out.get("latency_s", 0.0), True
                else:
                    t0 = time.perf_counter()
                    r = model.complete(pv.system, user)
                    lat = round(time.perf_counter() - t0, 4)
                    text, tin, tout = r.text, r.tokens_in, r.tokens_out
                    was_cached = False
                    if cache and key:
                        cache.set(key, {"text": text, "tokens_in": tin,
                                        "tokens_out": tout, "latency_s": lat})
                cost = model.cost(type("R", (), {"tokens_in": tin, "tokens_out": tout})())

                outcomes: list[CheckOutcome] = []
                for ch in case.checks:
                    # El juez LLM también se puede cachear (mismo prompt de juez).
                    er = evaluate(text, ch.type, ch.config, judge, case.input)
                    outcomes.append(CheckOutcome(ch.type, er.passed, er.score,
                                                 er.details, ch.weight))
                tot_w = sum(o.weight for o in outcomes) or 1.0
                score = round(sum(o.score * o.weight for o in outcomes) / tot_w, 4)
                results.append(CaseResult(case.id, pv.id, model_id, text, score,
                                          all(o.passed for o in outcomes),
                                          outcomes, lat, tin, tout,
                                          round(cost, 6), was_cached))

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return {
        "suite": suite.name,
        "timestamp": ts,
        "results": [asdict(r) for r in results],
        "cache_stats": cache.stats() if cache else {},
    }
