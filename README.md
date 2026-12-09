# aikit — reusable toolkit for AI projects

Building blocks I reuse in every AI consulting and integration project: an LLM client with retries, clear error messages, validation, versioned prompts, prompt evaluation, batch processing that never fails silently, and logging.

Extracted from my Ironhack labs (M2.01 Prompt Engineering, M2.02 Python for Low Code) and lectures and kept project-neutral.
Companion to my [AI Consulting Runbook](https://github.com/sajesh-s/ai-consulting-runbook).

## Install

```bash
# in a project (pin a version)
pip install "aikit @ git+https://github.com/sajesh-s/ai-toolkit@v0.2.0"

# working on the toolkit itself
git clone https://github.com/sajesh-s/ai-toolkit && cd ai-toolkit
pip install -e ".[dev]"
pytest                       # 60 tests, no API key or network needed
```

Put your key in a `.env` file (never commit it): `OPENAI_API_KEY=sk-...`. Optional: `OPENAI_MODEL`, `OPENAI_BASE_URL` (any OpenAI-compatible endpoint, e.g. a local Ollama server).

## Modules

| Module | What you get | Use it for |
|---|---|---|
| `aikit.llm` | `LLMClient` (timeout, retry with exponential backoff, only for temporary errors), `client_from_env()`, `extract_text()`, `api_error_suggestion()` | Every LLM call |
| `aikit.errors` | `format_error()` — what failed, where, how to fix it | Every `except` block |
| `aikit.io` | `load_json_file()`, `save_json()`, `parse_json_output()` (handles ```json fences) | Reading inputs, saving results, reading model JSON |
| `aikit.validation` | `validate()` → `(obj, errors)`, `describe_errors()`, `ok()` / `fail()` response envelope | Validate at both edges; one response shape |
| `aikit.prompts` | `PromptTemplate` (name + version + placeholders), `PromptRegistry` | Prompts in git, compare v1 vs v2 |
| `aikit.evals` | `run_repeated()`, `consistency()`, `summarize_checks()`, `compare_versions()`, `format_table()`, `RunLog` (CSV of every output) | Testing prompts properly |
| `aikit.batch` | `process_batch()` → `BatchResult` | Skip-and-report item errors; stop loudly on key/model errors |
| `aikit.logging_setup` | `setup_logging()` — clean console + full DEBUG file | Every script |
| `aikit.costs` | `cost_per_call()`, `monthly_inference_cost()`, `build_cost()`, `scenarios()` (1×/10×/100×), `budget_runway()`, `format_scenarios()` | Quotes, proposals, cost alerts. → [runbook entry](https://github.com/sajesh-s/ai-consulting-runbook/blob/main/02-solution-design/cost-estimation.md) |

## Quick examples

**Call a model with retries**
```python
from aikit.llm import client_from_env

llm = client_from_env()                       # reads .env
print(llm.text("Write a 5-word slogan for a bakery.", system="Be playful.", temperature=0.7))
```

**Validate input, return one response shape**
```python
from pydantic import BaseModel, Field
from aikit.validation import validate, ok, fail

class Request(BaseModel):
    name: str
    price: float = Field(gt=0)

req, errors = validate(Request, payload)
if errors:
    return fail(errors, stage="input")        # no API call spent
return ok({"description": llm.text(...)})
```

**Estimate cost at 1×, 10× and 100× usage**
```python
from aikit.costs import ModelPrice, scenarios, format_scenarios

price = ModelPrice(input_per_1m=3.0, output_per_1m=15.0)   # look up current prices
print(format_scenarios(scenarios(30_000, prompt_tokens=1_500, completion_tokens=300,
                                 price=price, monthly_fixed=150)))
```

**Compare two prompt versions**
```python
from aikit.evals import run_repeated, compare_versions, format_table, RunLog

outputs = {v: run_repeated(lambda: llm.text(p, temperature=1.0), runs=10) for v, p in prompts.items()}
print(format_table(compare_versions(outputs, check=my_check)))
```

**Process a batch without failing silently**
```python
from aikit.batch import process_batch

result = process_batch(products, lambda p: describe(p, llm), item_id=lambda p: p.id)
print(result.summary())                       # "2 succeeded, 1 failed"
```

Full working examples: [`examples/product_generator.py`](examples/product_generator.py) (Lab M2.02 rebuilt on aikit) and [`examples/prompt_eval.py`](examples/prompt_eval.py) (Lab M2.01 method).

## Rules for this repo

1. **Nothing project-specific.** Product fields, client prompts and business rules stay in the project.
2. **One job per function**, settings passed in as arguments or env vars.
3. **Every function has a test** that runs without an API key.
4. **Tag every release** (`git tag v0.2.0 && git push --tags`) and note it in [CHANGELOG.md](CHANGELOG.md). Projects pin a tag, so changes never break old work.

## Roadmap
- RAG helpers: chunking, embeddings, retrieval (Ironhack week 3)
- LLM-as-a-judge evals
- Structured-output helper (`responses.parse` with a Pydantic model)
- Token and cost tracking per run
