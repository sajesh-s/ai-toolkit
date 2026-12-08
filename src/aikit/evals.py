"""Prompt evaluation: run a prompt many times, check every output, compare versions, save every run.

Method (from Ironhack Lab M2.01):
  1. Fix the input, model and temperature; change one prompt variable at a time.
  2. Test at the default temperature (1.0) - temperature 0 can hide a broken prompt.
  3. Run each version 5-15 times and save every output (RunLog).
  4. Score with check functions (valid format, required fields, length...) - not only exact match.
"""

import csv
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Union

CheckFn = Callable[[str], dict[str, Union[bool, int, float]]]


def run_repeated(
    generate: Callable[[], str],
    runs: int = 5,
    delay_seconds: float = 0.25,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Call generate() `runs` times in a row and return every output.

    Example: run_repeated(lambda: client.text(prompt, temperature=1.0), runs=15)
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    outputs = []
    for index in range(runs):
        outputs.append(generate())
        if index < runs - 1 and delay_seconds > 0:
            sleep(delay_seconds)
    return outputs


def consistency(outputs: list[str]) -> dict[str, int]:
    """Exact-match consistency: share of runs equal to the most common output (whitespace-trimmed).

    Strict by design - for free text, use check functions instead.
    """
    if not outputs:
        raise ValueError("consistency() needs at least one output")
    counts = Counter(o.strip() for o in outputs)
    top = counts.most_common(1)[0][1]
    return {"runs": len(outputs), "unique": len(counts), "consistency_pct": round(100 * top / len(outputs))}


def summarize_checks(outputs: list[str], check: CheckFn) -> dict[str, dict[str, Any]]:
    """Run a check function on every output and summarise each check.

    Boolean checks -> {"passed": n, "total": n, "pct": n}; numeric checks -> {"min", "max", "avg"}.
    """
    if not outputs:
        raise ValueError("summarize_checks() needs at least one output")
    results = [check(o) for o in outputs]
    summary: dict[str, dict[str, Any]] = {}
    for key in results[0]:
        values = [r[key] for r in results]
        if all(isinstance(v, bool) for v in values):
            passed = sum(values)
            summary[key] = {"passed": passed, "total": len(values), "pct": round(100 * passed / len(values))}
        else:
            summary[key] = {"min": min(values), "max": max(values), "avg": round(sum(values) / len(values), 1)}
    return summary


def _cell(stats: dict[str, Any]) -> str:
    if "passed" in stats:
        return f"{stats['passed']}/{stats['total']} ({stats['pct']}%)"
    return f"{stats['min']}-{stats['max']}"


def compare_versions(versions: dict[str, list[str]], check: Optional[CheckFn] = None) -> list[dict[str, str]]:
    """Compare prompt versions side by side. versions = {"v1": outputs, "v2": outputs}.

    Returns one row per check (plus exact-match consistency): {"check": name, "v1": "3/15 (20%)", ...}.
    """
    rows: list[dict[str, str]] = []
    if check is not None:
        summaries = {label: summarize_checks(outs, check) for label, outs in versions.items()}
        for key in next(iter(summaries.values())):
            rows.append({"check": key, **{label: _cell(s[key]) for label, s in summaries.items()}})
    rows.append({
        "check": "exact-match consistency",
        **{label: f"{consistency(outs)['consistency_pct']}%" for label, outs in versions.items()},
    })
    return rows


def format_table(rows: list[dict[str, str]]) -> str:
    """Plain-text table for printing compare_versions() rows."""
    if not rows:
        return ""
    headers = list(rows[0])
    widths = {h: max(len(h), *(len(str(r.get(h, ""))) for r in rows)) for h in headers}
    line = lambda r: "  ".join(str(r.get(h, "")).ljust(widths[h]) for h in headers)  # noqa: E731
    return "\n".join([line({h: h for h in headers}), line({h: "-" * widths[h] for h in headers}), *map(line, rows)])


class RunLog:
    """Append every model output to a CSV, one row per run.

    Saving the same (experiment, task, prompt_version) again replaces those rows,
    so re-running a notebook cell doesn't create duplicates.
    """

    FIELDS = ["timestamp_utc", "experiment", "task", "prompt_version", "model", "temperature", "run", "output"]

    def __init__(self, path: Union[str, Path] = "results/runs.csv") -> None:
        self.path = Path(path)

    def save(
        self,
        task: str,
        prompt_version: str,
        outputs: list[str],
        model: str = "",
        temperature: Optional[float] = None,
        experiment: str = "",
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key = (str(experiment), task, prompt_version)
        rows = [r for r in self.read() if (r["experiment"], r["task"], r["prompt_version"]) != key]
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows += [
            {"timestamp_utc": stamp, "experiment": experiment, "task": task, "prompt_version": prompt_version,
             "model": model, "temperature": "" if temperature is None else temperature, "run": i, "output": out}
            for i, out in enumerate(outputs, start=1)
        ]
        with self.path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def read(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def outputs(self, task: str, prompt_version: str, experiment: str = "") -> list[str]:
        """Load saved outputs back, e.g. to re-score them with a new check without new API calls."""
        return [r["output"] for r in self.read()
                if (r["experiment"], r["task"], r["prompt_version"]) == (str(experiment), task, prompt_version)]
