"""Compare two versions of a prompt the Lab M2.01 way, using aikit.evals.

Same input, same model, same temperature; only the prompt changes. Every output is saved,
so you can re-score later with new checks without paying for new API calls.

Run:
    python prompt_eval.py --runs 10
"""

import argparse
import sys

from aikit.evals import RunLog, compare_versions, format_table, run_repeated
from aikit.llm import client_from_env
from aikit.logging_setup import setup_logging
from aikit.prompts import PromptRegistry, PromptTemplate

MESSAGE = "I love this product! It's exactly what I needed."
LABELS = {"positive", "negative", "neutral"}

PROMPTS = PromptRegistry(
    PromptTemplate("sentiment", "v1", 'Classify this customer message: "{message}"'),
    PromptTemplate(
        "sentiment", "v2",
        "Classify the sentiment of the customer message as exactly one of: positive, negative, neutral.\n"
        "Answer with the label only, in lowercase, no punctuation.\n\n"
        'Message: "{message}"',
    ),
)


def check_sentiment(output: str) -> dict:
    """Checks that matter for the client: is it a usable label, and is it short?"""
    text = output.strip()
    return {
        "valid_label_only": text in LABELS,
        "uses_markdown": "**" in text,
        "words": len(text.split()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0, help="Default 1.0: don't hide variation")
    args = parser.parse_args()
    setup_logging(("aikit",), console_level="WARNING", app_name="prompt_eval")

    llm = client_from_env()
    log = RunLog("results/runs.csv")
    outputs = {}
    for version in PROMPTS.versions("sentiment"):
        prompt = PROMPTS.get("sentiment", version).render(message=MESSAGE)
        outputs[version] = run_repeated(lambda: llm.text(prompt, temperature=args.temperature), runs=args.runs)
        log.save("sentiment", version, outputs[version], model=llm.model, temperature=args.temperature)

    print(format_table(compare_versions(outputs, check_sentiment)))
    print(f"\nAll outputs saved to {log.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
