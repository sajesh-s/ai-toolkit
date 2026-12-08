"""Named, versioned prompt templates.

Keep prompts in code (and git) like any other code: one PromptTemplate per version,
so you can compare v1 vs v2 in an eval and roll back.
"""

import string
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class PromptTemplate:
    """A prompt with a name, a version and {placeholders}.

    Example:
        SENTIMENT_V3 = PromptTemplate(
            name="sentiment", version="v3",
            template='Classify as positive, negative or neutral. Answer with the label only.\\n\\n"{message}"',
        )
        SENTIMENT_V3.render(message="I love it!")
    """

    name: str
    version: str
    template: str
    system: Optional[str] = None
    notes: str = ""
    params: dict[str, Any] = field(default_factory=dict)  # e.g. {"temperature": 0.2}

    @property
    def id(self) -> str:
        return f"{self.name}:{self.version}"

    @property
    def placeholders(self) -> set[str]:
        return {f for _, f, _, _ in string.Formatter().parse(self.template) if f}

    def render(self, **values: Any) -> str:
        """Fill the placeholders. Raise KeyError naming every missing one."""
        missing = self.placeholders - values.keys()
        if missing:
            raise KeyError(f"Prompt {self.id} is missing values for: {', '.join(sorted(missing))}")
        return self.template.format(**values)


class PromptRegistry:
    """Keep all versions of all prompts in one place: registry.get('sentiment') -> latest version."""

    def __init__(self, *prompts: PromptTemplate) -> None:
        self._prompts: dict[str, dict[str, PromptTemplate]] = {}
        for p in prompts:
            self.add(p)

    def add(self, prompt: PromptTemplate) -> None:
        versions = self._prompts.setdefault(prompt.name, {})
        if prompt.version in versions:
            raise ValueError(f"Prompt {prompt.id} is already registered")
        versions[prompt.version] = prompt

    def get(self, name: str, version: Optional[str] = None) -> PromptTemplate:
        """Return one version, or the latest one (the last added) if version is None."""
        if name not in self._prompts:
            raise KeyError(f"No prompt named '{name}'. Known: {', '.join(sorted(self._prompts)) or 'none'}")
        versions = self._prompts[name]
        if version is None:
            return list(versions.values())[-1]
        if version not in versions:
            raise KeyError(f"No version '{version}' of '{name}'. Known: {', '.join(versions)}")
        return versions[version]

    def versions(self, name: str) -> list[str]:
        return list(self._prompts.get(name, {}))
