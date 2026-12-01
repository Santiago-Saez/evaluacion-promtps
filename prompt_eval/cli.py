"""CLI: `python -m prompt_eval run --suite ... --prompts ...`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cache import DiskCache
from .cases import load_suite
from .models import model_from_config
from .report import build_report, find_cross_prompt_regressions, load_latest, render_markdown
from .runner import build_judge, load_prompts, run_suite


def cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    prompts, models_cfg, judge_cfg = load_prompts(args.prompts)
    models = {m["id"]: model_from_config(m) for m in models_cfg}
    judge = build_judge(judge_cfg, models)

    cache = DiskCache(args.cache) if not args.no_cache else None
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    baseline = None
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    elif not args.no_compare_previous:
        prev = load_latest(runs_dir)
        # No compararse contra sí mismo: latest.json es la ejecución anterior
        # salvo que acabemos de escribir en este mismo run (aún no lo hicimos).
        baseline = prev

    run = run_suite(suite, prompts, models, judge, cache)
    if cache:
        cache.close()

    ts = run["timestamp"]
    (runs_dir / f"run-{ts}.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    (runs_dir / "latest.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")

    report = build_report(run, baseline, args.min_drop)

    # Comparación entre prompts dentro de la misma ejecución (lo esencial para
    # detectar regresiones al cambiar un prompt).
    cross: dict[str, list] = {}
    if args.compare_prompts:
        base, *rest = args.compare_prompts
        for cand in rest or [p.id for p in prompts if p.id != base]:
            if cand == base:
                continue
            cross[cand] = find_cross_prompt_regressions(run, base, cand, args.min_drop)
        report["regressions_vs_baseline_prompt"] = {
            cand: regs for cand, regs in cross.items()
        }

    out_md = render_markdown(report, run)
    if cross:
        out_md += "\n## Regresiones entre prompts (misma ejecución)\n"
        for cand, regs in cross.items():
            out_md += f"\n### `{args.compare_prompts[0]}` → `{cand}`: {len(regs)} regresiones\n"
            if not regs:
                out_md += "Sin regresiones. ✅\n"
            for r in regs:
                out_md += (f"- `{r['model_id']}`/`{r['case_id']}`: "
                           f"{r['before']:.3f} → {r['after']:.3f} (caída {r['drop']:.3f})\n")

    if args.report:
        Path(args.report).write_text(out_md, encoding="utf-8")
    (runs_dir / f"report-{ts}.md").write_text(out_md, encoding="utf-8")
    print(out_md)

    n_fail = sum(1 for r in run["results"] if not r["passed"])
    n_reg = report["n_regressions"]
    print(f"[resumen] casos fallidos={n_fail} regresiones_vs_anterior={n_reg}",
          file=sys.stderr)
    if args.fail_on_regression and (n_reg > 0 or any(cross.values())):
        return 2
    if args.fail_on_fail and n_fail > 0:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="prompt-eval",
                                description="Evalúa prompts y detecta regresiones.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Ejecuta la suite y genera el informe.")
    r.add_argument("--suite", required=True, help="YAML con los casos de prueba")
    r.add_argument("--prompts", required=True, help="YAML con prompts y modelos")
    r.add_argument("--runs-dir", default="runs", help="Dónde guardar ejecuciones")
    r.add_argument("--report", default=None, help="Ruta del informe .md")
    r.add_argument("--baseline", default=None, help="JSON de ejecución previa para comparar")
    r.add_argument("--no-compare-previous", action="store_true")
    r.add_argument("--compare-prompts", nargs="+", default=None, metavar="PROMPT_ID",
                   help="Primer ID = baseline, resto = candidatos. Detecta regresiones al cambiar un prompt.")
    r.add_argument("--min-drop", type=float, default=0.01)
    r.add_argument("--cache", default=".prompt_eval_cache.sqlite")
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--fail-on-regression", action="store_true", help="exit 2 si hay regresiones (útil en CI)")
    r.add_argument("--fail-on-fail", action="store_true", help="exit 1 si hay fallos (útil en CI)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
