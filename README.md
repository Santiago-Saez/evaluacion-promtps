# prompt-eval — framework de evaluación de prompts

Lo esencial: **detectar regresiones al cambiar un prompt**.

- Casos en YAML (`input` + `checks`: `exact`, `regex`/`contains`, `semantic`, `llm_judge` con rúbrica explícita).
- Misma suite contra **varios prompts × varios modelos**.
- Informe comparativo: puntuación, coste, latencia, fallos y **casos que empeoraron**.
- **Caché en disco** de respuestas: no pagas dos veces por lo mismo.
- Pensado para CI: `--fail-on-regression` devuelve exit 2.

## Instalación

```bash
pip install -r requirements.txt   # solo PyYAML obligatorio
pip install -e .                  # instala el comando prompt-eval
```

## Uso mínimo

```bash
# 1. Define casos en examples/suite.yaml y prompts+modelos en examples/prompts.yaml
python -m prompt_eval run \
  --suite examples/suite.yaml \
  --prompts examples/prompts.yaml \
  --compare-prompts v1-corto v2-cordial \
  --report runs/report.md
```

Salida: tabla comparativa + regresiones vs ejecución anterior + regresiones
entre prompts de la misma ejecución + detalle de fallos. Además guarda
`runs/run-<timestamp>.json` y actualiza `runs/latest.json` (baseline automática).

## Casos (YAML)

```yaml
cases:
  - id: saludo-01
    input: "Hello, how are you?"
    checks:
      - type: regex
        pattern: "(?i)hola"
      - type: semantic
        expected: "Hola, ¿cómo estás?"
        threshold: 0.5        # método: blended|tfidf|token_f1|sequence|embeddings
      - type: llm_judge
        threshold: 0.6
        rubric:
          - criterion: "cordialidad"
            weight: 1.0
            score_5: "cálido y cordial"
            score_1: "frío o ausente"
```

Azúcar sintáctico: `expected:`, `pattern:` o `rubric:` a nivel de caso generan el check correspondiente.

## Evaluadores

| Tipo | Qué hace |
|---|---|
| `exact` | Coincidencia exacta (opcs: `case_sensitive`, `strip`) |
| `regex` / `contains` | Patrón o subcadena |
| `semantic` | Similitud 0–1 sin dependencias pesadas (`blended` = TF-IDF + secuencia); `embeddings` usa sentence-transformers si está instalado, si no degrada a `blended` |
| `llm_judge` | Juez con **rúbrica explícita**: puntúa 1–5 por criterio, normaliza a 0–1 con pesos. Requiere `judge:` en prompts.yaml |

## Prompts y modelos (YAML)

```yaml
prompts:
  - id: v1-corto
    system: "Responde breve."
    template: "{input}"        # {input} = entrada del caso

models:
  - id: gpt-4o-mini
    provider: openai_compatible  # openai | ollama | vllm | litellm | mock
    base_url: https://api.openai.com/v1
    api_key: ${OPENAI_API_KEY}   # o env OPENAI_API_KEY
    input_per_1k: 0.00015
    output_per_1k: 0.0006

judge:
  rule_based: true   # demo offline por keywords; en prod: {model: gpt-4o-mini}
```

## Detectar regresiones (el flujo clave)

1. **Entre ejecuciones**: cada `run` compara contra `runs/latest.json` (o `--baseline runs/run-....json`). El informe lista casos con caída de score ≥ `--min-drop`.
2. **Entre prompts**: `--compare-prompts v1 v2` compara el candidato `v2` contra el baseline `v1` en la misma ejecución, por modelo y caso.
3. **En CI**: `--fail-on-regression` → exit 2 si algo empeoró; `--fail-on-fail` → exit 1 si hay fallos.

## Caché

Clave = `sha256(modelo, prompt_id, system, user)`. Segunda ejecución idéntica = 0 llamadas (ver `cache_stats` en el informe). `--no-cache` la desactiva.

## Tests

```bash
pip install pytest
pytest -q
```
