"""Product description generator (Ironhack Lab M2.02), rebuilt on aikit.

Compare with the lab version: the project file now only holds what is specific to products
(the Product model, the prompt, the output record). Loading, validation errors, the API client,
retries, batch handling and logging all come from aikit.

Run:
    pip install -e ..            # or: pip install "aikit @ git+https://github.com/sajesh-s/ai-toolkit@v0.1.0"
    echo "OPENAI_API_KEY=sk-..." > .env
    python product_generator.py data/products.json -o results.json
"""

import argparse
import logging
import sys
from typing import Optional

from openai import OpenAIError
from pydantic import BaseModel, Field

from aikit.batch import process_batch
from aikit.errors import format_error
from aikit.io import load_json_file, save_json
from aikit.llm import LLMClient, api_error_suggestion, client_from_env
from aikit.logging_setup import setup_logging
from aikit.prompts import PromptTemplate
from aikit.validation import describe_errors, validate

logger = logging.getLogger("product_generator")


# --- Project-specific: the data, the prompt, the output -----------------------
class Product(BaseModel):
    id: str
    name: str
    category: str
    price: float = Field(gt=0)
    features: list[str] = []


DESCRIPTION_PROMPT = PromptTemplate(
    name="product_description",
    version="v1",
    template=(
        "Create a product description for:\n"
        "Name: {name}\nCategory: {category}\nPrice: ${price:.2f}\nFeatures: {features}\n\n"
        "Use only the facts above. Do not invent specifications."
    ),
)


def load_products(path: str) -> list[Product]:
    """Load the file and keep only valid products; log every invalid field."""
    data = load_json_file(path)
    raw = data.get("products") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        error = KeyError("products")
        logger.error(format_error("load_products", error, location=f"File '{path}', key 'products'",
                                  suggestion='The file must contain {"products": [ ... ]}.'))
        raise error
    products = []
    for item in raw:
        product, errors = validate(Product, item)
        if product is None:
            pid = item.get("id", "unknown") if isinstance(item, dict) else "unknown"
            logger.error(f"Invalid product '{pid}' (skipped):\n{describe_errors(errors)}")
        else:
            products.append(product)
    logger.info(f"Validated {len(products)} of {len(raw)} products.")
    return products


def describe(product: Product, llm: LLMClient) -> dict[str, str]:
    """One product -> prompt -> API (with retries) -> result record."""
    prompt = DESCRIPTION_PROMPT.render(
        name=product.name, category=product.category, price=product.price,
        features=", ".join(product.features) or "none listed",
    )
    try:
        text = llm.text(prompt)
    except OpenAIError as e:
        logger.error(format_error("describe", e, location=f"Product {product.id}, model '{llm.model}'",
                                  suggestion=api_error_suggestion(e)))
        raise
    return {"product_id": product.id, "name": product.name, "description": text,
            "prompt": DESCRIPTION_PROMPT.id}


# --- Orchestration -------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate product descriptions.")
    parser.add_argument("input", nargs="?", default="data/products.json")
    parser.add_argument("-o", "--output", default="results.json")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    log_file = setup_logging(("aikit", "product_generator"), console_level=args.log_level,
                             app_name="product_generator")
    logger.info(f"Run started (log: {log_file})")

    try:
        products = load_products(args.input)
        if not products:
            logger.warning("No valid products. Nothing was sent to the API.")
            return 1
        llm = client_from_env()
        batch = process_batch(products, lambda p: describe(p, llm), item_id=lambda p: p.id)
        save_json(batch.results, args.output)
        if batch.failures:
            save_json(batch.failures, args.output.replace(".json", "_failures.json"))
    except (OSError, ValueError, KeyError):
        logger.error("Run stopped. See the ERROR message above.")
        return 1

    logger.info(f"Done: {batch.summary()}")
    return 0 if batch.ok else 2


if __name__ == "__main__":
    sys.exit(main())
