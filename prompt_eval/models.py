"""Adaptadores de modelo: Mock (tests), OpenAI-compatible (OpenAI, Ollama, etc.)."""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any


# Precios USD por 1K tokens (orientativos; ajústalos en prompts.yaml con
# `input_per_1k` / `output_per_1k`). Sirven para comparar coste relativo.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "gpt-4.1-mini": (0.0004, 0.0016),
}


def estimate_tokens(text: str) -> int:
    """Estimación barata: ~4 chars por token."""
    return max(1, len(text) // 4)


@dataclass
class ModelResponse:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    cached: bool = False


@dataclass
class BaseModel:
    id: str
    input_per_1k: float = 0.0
    output_per_1k: float = 0.0

    def complete(self, system: str, user: str) -> ModelResponse:
        raise NotImplementedError

    def cost(self, r: ModelResponse) -> float:
        return r.tokens_in / 1000 * self.input_per_1k + r.tokens_out / 1000 * self.output_per_1k


@dataclass
class MockModel(BaseModel):
    """Modelo determinista para demos/tests. `responses` mapea substring->respuesta."""
    responses: dict[str, str] = field(default_factory=dict)
    default: str = "respuesta mock"
    latency: float = 0.01

    def complete(self, system: str, user: str) -> ModelResponse:
        t0 = time.perf_counter()
        text = self.default
        for k, v in self.responses.items():
            if k in user or k in system:
                text = v
                break
        dt = time.perf_counter() - t0 + self.latency
        return ModelResponse(text=text,
                             tokens_in=estimate_tokens(system + user),
                             tokens_out=estimate_tokens(text),
                             latency_s=round(dt, 4))


@dataclass
class OpenAICompatibleModel(BaseModel):
    """Cualquier endpoint /v1/chat/completions (OpenAI, Ollama, vLLM, LiteLLM...)."""
    base_url: str = "http://localhost:11434/v1"
    model: str = "llama3"
    api_key: str = ""
    temperature: float = 0.0
    timeout: int = 60

    def complete(self, system: str, user: str) -> ModelResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system} if system else None,
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        payload["messages"] = [m for m in payload["messages"] if m]
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **(
                {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        dt = time.perf_counter() - t0
        msg = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return ModelResponse(
            text=msg,
            tokens_in=int(usage.get("prompt_tokens", estimate_tokens(system + user))),
            tokens_out=int(usage.get("completion_tokens", estimate_tokens(msg))),
            latency_s=round(dt, 4),
        )


@dataclass
class RuleJudge:
    """Juez sin modelo: puntúa por palabras clave (para demos offline).

    Rúbrica: [{criterion, weight, keywords: [...], score_5, score_1}].
    Si la salida contiene alguna keyword -> 5, si no -> 2.
    """
    def judge(self, output: str, rubric: list[dict[str, Any]],
              case_input: str = "") -> dict[str, Any]:
        low = output.lower()
        scores = {}
        for item in rubric:
            name = item.get("criterion", item.get("name", "?"))
            kws = [str(k).lower() for k in item.get("keywords", [])]
            scores[name] = 5.0 if (not kws or any(k in low for k in kws)) else 2.0
        return {"scores": scores, "reasoning": "RuleJudge por keywords (offline)"}


@dataclass
class LLMJudge:
    """Juez basado en modelo con rúbrica explícita (1-5 por criterio)."""
    model: BaseModel
    template: str = (
        "Evalúa la RESPUESTA según la rúbrica. Responde SOLO en JSON "
        '{"scores": {{"<criterio>": 1-5}}, "reasoning": "..."}.\n\n'
        "RÚBRICA:\n{rubric}\n\nENTRADA:\n{input}\n\nRESPUESTA:\n{output}"
    )

    def judge(self, output: str, rubric: list[dict[str, Any]],
              case_input: str = "") -> dict[str, Any]:
        lines = []
        for item in rubric:
            lines.append(
                f"- {item.get('criterion', item.get('name', '?'))} "
                f"(peso {item.get('weight', 1.0)}): "
                f"5={item.get('score_5', 'excelente')} / "
                f"1={item.get('score_1', 'deficiente')}"
            )
        prompt = self.template.format(rubric="\n".join(lines),
                                      input=case_input, output=output)
        r = self.model.complete("", prompt)
        try:
            start, end = r.text.find("{"), r.text.rfind("}") + 1
            return json.loads(r.text[start:end])
        except Exception:
            return {"scores": {}, "reasoning": f"juez no devolvió JSON: {r.text[:200]}"}


def model_from_config(cfg: dict[str, Any]) -> BaseModel:
    """Construye un modelo desde prompts.yaml: {id, provider, ...}."""
    mid = str(cfg.get("id", "model"))
    provider = str(cfg.get("provider", "mock"))
    per_in = float(cfg.get("input_per_1k",
                           DEFAULT_PRICING.get(mid, DEFAULT_PRICING.get(provider, (0, 0)))[0]))
    per_out = float(cfg.get("output_per_1k",
                            DEFAULT_PRICING.get(mid, DEFAULT_PRICING.get(provider, (0, 0)))[1]))
    if provider == "mock":
        return MockModel(id=mid, input_per_1k=per_in, output_per_1k=per_out,
                         responses=dict(cfg.get("responses", {})),
                         default=str(cfg.get("default", "respuesta mock")),
                         latency=float(cfg.get("latency", 0.01)))
    if provider in ("openai_compatible", "openai", "ollama", "vllm", "litellm"):
        import os
        return OpenAICompatibleModel(
            id=mid, input_per_1k=per_in, output_per_1k=per_out,
            base_url=str(cfg.get("base_url", "http://localhost:11434/v1")),
            model=str(cfg.get("model", mid)),
            api_key=str(cfg.get("api_key", "") or os.getenv("OPENAI_API_KEY", "")),
            temperature=float(cfg.get("temperature", 0.0)),
        )
    raise ValueError(f"provider desconocido: {provider}")
