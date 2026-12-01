"""Framework de evaluación de prompts: detecta regresiones al cambiar un prompt."""
from .cases import load_suite, TestCase, Check
from .evaluators import evaluate, EVALUATORS
from .runner import run_suite
from .report import build_report, find_regressions, render_markdown

__all__ = [
    "load_suite", "TestCase", "Check",
    "evaluate", "EVALUATORS",
    "run_suite",
    "build_report", "find_regressions", "render_markdown",
]

__version__ = "0.1.0"
