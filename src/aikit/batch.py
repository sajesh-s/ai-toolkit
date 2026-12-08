"""Process a list of items without failing silently.

Rule: if an error only affects one item -> skip it, report it, continue.
      if an error affects every item (bad key, no access, wrong model) -> stop and say so.
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Generic, TypeVar

from aikit.llm import RUN_LEVEL_ERRORS

logger = logging.getLogger("aikit.batch")

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class BatchResult(Generic[R]):
    results: list[R] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)
    stopped_early: bool = False

    @property
    def ok(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        stopped = " (run stopped early)" if self.stopped_early else ""
        return f"{len(self.results)} succeeded, {len(self.failures)} failed{stopped}"


def process_batch(
    items: list[T],
    handle: Callable[[T], R],
    item_id: Callable[[T], str] = str,
    stop_on: tuple[type[BaseException], ...] = RUN_LEVEL_ERRORS,
    skip_on: tuple[type[BaseException], ...] = (Exception,),
) -> BatchResult[R]:
    """Run handle(item) for every item.

    stop_on: errors that would hit every item -> stop; remaining items are listed as "Not attempted".
    skip_on: errors that only hit this item -> record the failure and continue.
    Anything else propagates.
    """
    batch: BatchResult[R] = BatchResult()
    total = len(items)
    for index, item in enumerate(items, start=1):
        ident = item_id(item)
        logger.info(f"[{index}/{total}] {ident}")
        try:
            batch.results.append(handle(item))
        except stop_on as e:
            rest = [item_id(i) for i in items[index:]]
            logger.error(f"Stopping: {type(e).__name__} affects every item. Failed: {ident}. "
                         f"Not attempted: {', '.join(rest) or 'none'}.")
            batch.failures.append({"id": ident, "error": f"{type(e).__name__}: {e}"})
            batch.failures += [{"id": i, "error": "Not attempted (run stopped)"} for i in rest]
            batch.stopped_early = True
            break
        except skip_on as e:
            logger.warning(f"Skipped {ident} ({type(e).__name__}: {e}). Continuing.")
            batch.failures.append({"id": ident, "error": f"{type(e).__name__}: {e}"})
    logger.info(f"Batch done: {batch.summary()}")
    return batch

