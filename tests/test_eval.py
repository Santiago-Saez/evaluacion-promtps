"""Smoke tests sin red ni API keys (usan MockModel y RuleJudge)."""
from prompt_eval.cases import load_suite
from prompt_eval.evaluators import evaluate
from prompt_eval.models import MockModel, RuleJudge
from prompt_eval.runner import PromptVersion, run_suite
from prompt_eval.report import build_report, find_cross_prompt_regressions
from prompt_eval.cache import DiskCache


def test_evaluators_basicos():
    assert evaluate("Hola mundo", "exact", {"expected": "hola mundo"}).passed
    assert not evaluate("Hola", "exact", {"expected": "Adiós"}).passed
    assert evaluate("Hola, ¿qué tal?", "regex", {"pattern": "(?i)hola"}).passed
    assert evaluate("hola cliente", "contains", {"substring": "cliente"}).passed
    r = evaluate("El gato descansa en el sofá.", "semantic",
                 {"expected": "El gato descansa en el sofá.", "threshold": 0.9})
    assert r.passed and r.score > 0.9
    r2 = evaluate("ok.", "llm_judge",
                  {"rubric": [{"criterion": "cordialidad",
                               "keywords": ["bienvenido", "gracias"]}],
                   "threshold": 0.6}, judge=RuleJudge(), case_input="x")
    assert not r2.passed  # "ok." no contiene keywords -> 2/5 = 0.25


def test_regression_detection(tmp_path):
    suite = load_suite("examples/suite.yaml")
    prompts = [PromptVersion(id="v1", template="{input}", system=""),
               PromptVersion(id="v2", template="{input}", system="")]
    good = MockModel(id="m", responses={"Hello": "Hola, bienvenido, gracias"},
                     default="Hola, bienvenido, gracias")
    bad = MockModel(id="m", responses={"Hello": "Hi there"},
                    default="ok.")
    run_good = run_suite(suite, prompts[:1], {"m": good}, judge=RuleJudge())
    run_bad = run_suite(suite, prompts[:1], {"m": bad}, judge=RuleJudge())
    rep = build_report(run_bad, run_good)
    assert rep["n_regressions"] > 0

    # Misma ejecución, dos prompts: el candidato que responde peor regresa.
    run_both = run_suite(
        suite,
        [PromptVersion(id="base", template="{input}"),
         PromptVersion(id="cand", template="{input}")],
        {"m-bueno": good}, judge=RuleJudge())
    # Forzamos una regresión editando el output del candidato
    for r in run_both["results"]:
        if r["prompt_id"] == "cand":
            r["score"] = 0.0
            r["passed"] = False
    regs = find_cross_prompt_regressions(run_both, "base", "cand")
    assert len(regs) > 0


def test_cache_evita_recomputo(tmp_path):
    from prompt_eval.cases import Suite, TestCase, Check
    suite = Suite(name="t", cases=[
        TestCase(id="a", input="hola", checks=[Check(type="contains", config={"substring": "x"})])])
    cache = DiskCache(tmp_path / "c.sqlite")
    m = MockModel(id="m", default="xyz")
    p = [PromptVersion(id="p", template="{input}")]
    run_suite(suite, p, {"m": m}, cache=cache)
    assert cache.stats()["misses"] == 1
    run_suite(suite, p, {"m": m}, cache=cache)
    assert cache.stats()["hits"] == 1
    cache.close()
