# Changelog

## v0.2.0 — 2026-12-09
From Ironhack Week 2, Day 3 (project management for AI projects).

- New `costs` module: `ModelPrice`, `cost_per_call`, `monthly_inference_cost` (input and output tokens priced separately), `build_cost` (labour includes working days per month), `scenarios` (1×, 10×, 100× usage with fixed costs), `budget_runway`, `format_scenarios`
- Example: `examples/cost_estimate.py`
- 60 tests, no API key or network needed

## v0.1.0 — 2026-12-08
First release, extracted from Ironhack labs M2.01 (prompt engineering) and M2.02 (refactoring).

- `llm`: `LLMClient` with timeout and retry with exponential backoff; `client_from_env`, `extract_text`, `api_error_suggestion`
- `errors`: `format_error`
- `io`: `load_json_file`, `save_json`, `strip_code_fences`, `parse_json_output`
- `validation`: `validate`, `field_errors`, `describe_errors`, `ok`, `fail`
- `prompts`: `PromptTemplate`, `PromptRegistry`
- `evals`: `run_repeated`, `consistency`, `summarize_checks`, `compare_versions`, `format_table`, `RunLog`
- `batch`: `process_batch`, `BatchResult`
- `logging_setup`: `setup_logging`
- Examples: product generator (M2.02) and prompt version comparison (M2.01)
- 43 tests, no API key or network needed
