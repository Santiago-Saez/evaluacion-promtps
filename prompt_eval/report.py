"""Informe comparativo: puntuación, coste, latencia + regresiones."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
import json


def summarize(run: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Agrega por (prompt_id, model_id): pass_rate, avg_score, coste, latencia."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in run["results"]:
        groups[(r["prompt_id"], r["model_id"])].append(r)
    out = {}
    for key, rs in groups.items():
        n = len(rs)
        out[key] = {
            "prompt_id": key[0], "model_id": key[1],
            "cases": n,
            "passed": sum(1 for r in rs if r["passed"]),
            "pass_rate": round(sum(1 for r in rs if r["passed"]) / n, 4) if n else 0.0,
            "avg_score": round(sum(r["score"] for r in rs) / n, 4) if n else 0.0,
            "total_cost_usd": round(sum(r["cost_usd"] for r in rs), 6),
            "avg_latency_s": round(sum(r["latency_s"] for r in rs) / n, 4) if n else 0.0,
            "total_tokens": sum(r["tokens_in"] + r["tokens_out"] for r in rs),
        }
    return out


def _index(run: dict[str, Any]) -> dict[tuple[str, str, str], dict]:
    return {(r["prompt_id"], r["model_id"], r["case_id"]): r for r in run["results"]}


def find_regressions(current: dict[str, Any], baseline: dict[str, Any],
                     min_drop: float = 0.01) -> list[dict[str, Any]]:
    """Casos que empeoraron respecto a la ejecución anterior.

    Compara por (prompt_id, model_id, case_id). Si un prompt es nuevo, se
    compara contra el mismo (model, caso) del prompt baseline que se indique
    con `baseline_prompt` (útil al cambiar un prompt y querer ver regresiones).
    """
    cur, base = _index(current), _index(baseline)
    regs = []
    for key, r in cur.items():
        b = base.get(key)
        if b is None:
            continue
        drop = round(b["score"] - r["score"], 4)
        if drop >= min_drop or (b["passed"] and not r["passed"]):
            regs.append({
                "prompt_id": key[0], "model_id": key[1], "case_id": key[2],
                "before": b["score"], "after": r["score"], "drop": drop,
                "was_passed": b["passed"], "now_passed": r["passed"],
                "output_before": b["output"][:500], "output_after": r["output"][:500],
            })
    return sorted(regs, key=lambda d: -d["drop"])


def find_cross_prompt_regressions(current: dict[str, Any],
                                  baseline_prompt: str, candidate_prompt: str,
                                  min_drop: float = 0.01) -> list[dict[str, Any]]:
    """Compara `candidate_prompt` contra `baseline_prompt` dentro de LA MISMA
    ejecución (caso típico: ¿mi nuevo prompt empeora algo?)."""
    by_key: dict[tuple[str, str], dict] = {
        (r["model_id"], r["case_id"]): r for r in current["results"]
        if r["prompt_id"] == baseline_prompt
    }
    regs = []
    for r in current["results"]:
        if r["prompt_id"] != candidate_prompt:
            continue
        b = by_key.get((r["model_id"], r["case_id"]))
        if b is None:
            continue
        drop = round(b["score"] - r["score"], 4)
        if drop >= min_drop or (b["passed"] and not r["passed"]):
            regs.append({
                "model_id": r["model_id"], "case_id": r["case_id"],
                "baseline_prompt": baseline_prompt, "candidate_prompt": candidate_prompt,
                "before": b["score"], "after": r["score"], "drop": drop,
            })
    return sorted(regs, key=lambda d: -d["drop"])


def build_report(current: dict[str, Any],
                 baseline: dict[str, Any] | None = None,
                 min_drop: float = 0.01) -> dict[str, Any]:
    summary = summarize(current)
    regs = find_regressions(current, baseline, min_drop) if baseline else []
    return {
        "suite": current.get("suite"),
        "timestamp": current.get("timestamp"),
        "baseline_timestamp": baseline.get("timestamp") if baseline else None,
        "summary": sorted(summary.values(),
                          key=lambda s: (-s["pass_rate"], -s["avg_score"])),
        "regressions_vs_previous_run": regs,
        "n_regressions": len(regs),
        "cache_stats": current.get("cache_stats", {}),
    }


def render_markdown(report: dict[str, Any], current: dict[str, Any]) -> str:
    L = [f"# Informe de evaluación — {report['suite']}",
         f"\nEjecución: `{report['timestamp']}`" + (
             f" · baseline: `{report['baseline_timestamp']}`" if report["baseline_timestamp"] else ""),
         "\n## Comparativa prompts × modelos\n",
         "| prompt | modelo | casos | pass rate | score medio | coste USD | latencia media (s) | tokens |",
         "|---|---|---|---|---|---|---|---|"]
    for s in report["summary"]:
        L.append(f"| {s['prompt_id']} | {s['model_id']} | {s['cases']} | "
                 f"{s['pass_rate']:.0%} | {s['avg_score']:.3f} | "
                 f"${s['total_cost_usd']:.4f} | {s['avg_latency_s']:.3f} | {s['total_tokens']} |")
    regs = report["regressions_vs_previous_run"]
    L.append(f"\n## Regresiones vs ejecución anterior ({len(regs)})\n")
    if not regs:
        L.append("Sin regresiones: ningún caso empeoró su puntuación. ✅")
    else:
        L.append("| prompt | modelo | caso | antes → después | caída |")
        L.append("|---|---|---|---|---|")
        for r in regs:
            flag = "❌" if r["now_passed"] is False and r["was_passed"] else "⚠️"
            L.append(f"| {r['prompt_id']} | {r['model_id']} | {r['case_id']} | "
                     f"{r['before']:.3f} → {r['after']:.3f} | {r['drop']:.3f} {flag} |")
        L.append("\n### Detalle de salidas")
        for r in regs:
            L.append(f"\n#### {r['prompt_id']} / {r['model_id']} / {r['case_id']}")
            L.append(f"- Antes ({r['before']:.3f}): {r['output_before']}")
            L.append(f"- Ahora ({r['after']:.3f}): {r['output_after']}")
    fails = [r for r in current["results"] if not r["passed"]]
    L.append(f"\n## Casos fallidos en esta ejecución ({len(fails)})\n")
    for r in fails[:50]:
        checks = "; ".join(f"{c['type']}: {c['details']}" for c in r["checks"])
        L.append(f"- `{r['prompt_id']}`/`{r['model_id']}`/`{r['case_id']}` "
                 f"score={r['score']:.3f} → {checks}")
    if len(fails) > 50:
        L.append(f"\n…y {len(fails) - 50} más (ver JSON).")
    L.append(f"\n_Caché: {report['cache_stats']}_")
    return "\n".join(L) + "\n"


def load_latest(runs_dir: Path) -> dict[str, Any] | None:
    latest = runs_dir / "latest.json"
    if latest.exists():
        return json.loads(latest.read_text(encoding="utf-8"))
    files = sorted(runs_dir.glob("run-*.json"))
    if not files:
        return None
    return json.loads(files[-1].read_text(encoding="utf-8"))
