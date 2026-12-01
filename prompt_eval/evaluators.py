"""Evaluadores: exact, regex/contains, similitud semántica y juez con rúbrica."""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class EvalResult:
    passed: bool
    score: float  # 0.0 - 1.0
    details: str = ""
    evaluator: str = ""


# ---------------------------------------------------------------- exact
def eval_exact(output: str, expected: str, case_sensitive: bool = False,
               strip: bool = True) -> EvalResult:
    a, b = output, expected
    if strip:
        a, b = a.strip(), b.strip()
    if not case_sensitive:
        a, b = a.lower(), b.lower()
    ok = a == b
    return EvalResult(passed=ok, score=1.0 if ok else 0.0,
                      details="coincidencia exacta" if ok else f"esperado {expected!r}, obtenido {output!r}",
                      evaluator="exact")


# ---------------------------------------------------------------- regex / contains
def eval_regex(output: str, pattern: str) -> EvalResult:
    try:
        m = re.search(pattern, output, re.DOTALL)
    except re.error as e:
        return EvalResult(False, 0.0, f"regex inválida: {e}", "regex")
    ok = m is not None
    return EvalResult(ok, 1.0 if ok else 0.0,
                      details=f"patrón /{pattern}/ {'encontrado' if ok else 'no encontrado'}",
                      evaluator="regex")


def eval_contains(output: str, substring: str, case_sensitive: bool = False) -> EvalResult:
    a, b = output, substring
    if not case_sensitive:
        a, b = a.lower(), b.lower()
    ok = b in a
    return EvalResult(ok, 1.0 if ok else 0.0,
                      details=f"contiene {substring!r}" if ok else f"no contiene {substring!r}",
                      evaluator="contains")


# ---------------------------------------------------------------- similitud semántica (sin dependencias pesadas)
def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _f1_tokens(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 1.0 if ta == tb else 0.0
    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    p = overlap / len(ta)
    r = overlap / len(tb)
    return 2 * p * r / (p + r)


def _tfidf_cosine(a: str, b: str) -> float:
    """Coseno TF-IDF sobre el par (barato, sin sklearn)."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 1.0 if ta == tb else 0.0
    vocab = set(ta) | set(tb)
    # IDF sobre 2 documentos
    idf = {}
    for t in vocab:
        df = (t in ta) + (t in tb)
        idf[t] = math.log(2 / df) + 1.0
    def vec(ts: list[str]) -> dict[str, float]:
        c = Counter(ts)
        n = len(ts)
        return {t: (c[t] / n) * idf[t] for t in set(ts)}
    va, vb = vec(ta), vec(tb)
    dot = sum(va.get(t, 0.0) * vb.get(t, 0.0) for t in vocab)
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def semantic_score(output: str, expected: str, method: str = "blended") -> float:
    """0-1. `method`: blended | tfidf | token_f1 | sequence."""
    if method == "tfidf":
        return _tfidf_cosine(output, expected)
    if method == "token_f1":
        return _f1_tokens(output, expected)
    if method == "sequence":
        return difflib.SequenceMatcher(None, output.lower(), expected.lower()).ratio()
    if method == "embeddings":
        return _embedding_score(output, expected)
    # blended: combina léxico (tfidf) y secuencia de caracteres
    tfidf = _tfidf_cosine(output, expected)
    seq = difflib.SequenceMatcher(None, output.lower(), expected.lower()).ratio()
    return 0.7 * tfidf + 0.3 * seq


def _embedding_score(a: str, b: str) -> float:
    """Embeddings reales si hay sentence-transformers; si no, blended."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        import math as _m
        global _EMB_MODEL
        try:
            _EMB_MODEL
        except NameError:
            _EMB_MODEL = None
        if _EMB_MODEL is None:
            _EMB_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        ea, eb = _EMB_MODEL.encode([a, b], normalize_embeddings=True)
        return float(sum(x * y for x, y in zip(ea, eb)))
    except Exception:
        tfidf = _tfidf_cosine(a, b)
        seq = difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
        return 0.7 * tfidf + 0.3 * seq


def eval_semantic(output: str, expected: str, threshold: float = 0.7,
                  method: str = "blended") -> EvalResult:
    s = semantic_score(output, expected, method=method)
    ok = s >= threshold
    return EvalResult(ok, round(s, 4),
                      details=f"similitud={s:.3f} (método={method}, umbral={threshold})",
                      evaluator="semantic")


# ---------------------------------------------------------------- juez con rúbrica explícita
class JudgeModel(Protocol):
    def judge(self, output: str, rubric: list[dict[str, Any]],
              case_input: str = "") -> dict[str, Any]:
        """Devuelve {'scores': {criterio: 1-5}, 'reasoning': str}."""
        ...


def eval_llm_judge(output: str, rubric: list[dict[str, Any]],
                   judge: JudgeModel | None, case_input: str = "",
                   threshold: float = 0.7) -> EvalResult:
    if not rubric:
        return EvalResult(False, 0.0, "rúbrica vacía", "llm_judge")
    if judge is None:
        return EvalResult(False, 0.0,
                          "sin modelo juez configurado (ver prompts.yaml: judge_model)",
                          "llm_judge")
    res = judge.judge(output, rubric, case_input)
    scores: dict[str, float] = res.get("scores", {})
    reasoning: str = res.get("reasoning", "")
    total_w, weighted = 0.0, 0.0
    for item in rubric:
        name = item.get("criterion", item.get("name", "?"))
        w = float(item.get("weight", 1.0))
        s = float(scores.get(name, 1))  # 1-5
        s = min(5.0, max(1.0, s))
        weighted += ((s - 1) / 4) * w
        total_w += w
    score = weighted / total_w if total_w else 0.0
    ok = score >= threshold
    detail = f"score={score:.3f} (umbral={threshold}) notas={scores}"
    if reasoning:
        detail += f" | {reasoning[:300]}"
    return EvalResult(ok, round(score, 4), detail, "llm_judge")


# ---------------------------------------------------------------- despacho
def evaluate(output: str, check_type: str, config: dict[str, Any],
             judge: JudgeModel | None = None, case_input: str = "") -> EvalResult:
    t = check_type.lower()
    if t == "exact":
        return eval_exact(output, str(config.get("expected", "")),
                          bool(config.get("case_sensitive", False)),
                          bool(config.get("strip", True)))
    if t == "regex":
        return eval_regex(output, str(config.get("pattern", "")))
    if t == "contains":
        return eval_contains(output, str(config.get("substring", config.get("expected", ""))),
                             bool(config.get("case_sensitive", False)))
    if t in ("semantic", "similarity", "semantica"):
        return eval_semantic(output, str(config.get("expected", "")),
                             float(config.get("threshold", 0.7)),
                             str(config.get("method", "blended")))
    if t in ("llm_judge", "judge", "rubric"):
        rubric = config.get("rubric", config.get("criteria", []))
        return eval_llm_judge(output, list(rubric), judge, case_input,
                              float(config.get("threshold", 0.7)))
    raise ValueError(f"Evaluador desconocido: {check_type}")


EVALUATORS = ("exact", "regex", "contains", "semantic", "llm_judge")
