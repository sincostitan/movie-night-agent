"""Prompt templates. Each .md file has a '## System' and a '## User' section.

Placeholders look like {name} and are filled with plain str.replace, so JSON
braces inside a template are safe.
"""

from __future__ import annotations

from pathlib import Path

PROMPT_DIR = Path(__file__).parent


def load_prompt(name: str, **values: str) -> tuple[str, str]:
    """Return (system, user) text for prompt file `name`.md with placeholders filled."""
    text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
    _, _, rest = text.partition("## System")
    system, _, user = rest.partition("## User")
    for key, value in values.items():
        system = system.replace("{" + key + "}", value)
        user = user.replace("{" + key + "}", value)
    return system.strip(), user.strip()
