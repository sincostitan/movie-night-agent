"""Test-set format and loader.

Each line of eval/testset.jsonl is one `EvalCase`. The `gold` block is written
by hand and is what metrics are measured against — NOT the agent's own
extraction (otherwise an extraction mistake would hide constraint violations).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agent.schemas import ConflictKind, HardConstraints

Category = Literal[
    "standard",     # clear request, should succeed
    "conflict",     # contains a conflict the agent must detect and resolve
    "impossible",   # no movie in the DB can satisfy it; expect relax-and-disclose or no_results
    "vague",        # few constraints ("something fun tonight")
    "multi_turn",   # has follow-up feedback turns
]

ExpectedOutcome = Literal["recommend", "relax_and_disclose", "no_results"]


class Gold(BaseModel):
    hard: HardConstraints = Field(description="Effective constraints incl. the age-derived rating.")
    expected_conflicts: list[ConflictKind] = Field(default_factory=list)
    expected_outcome: ExpectedOutcome = "recommend"


class FollowUp(BaseModel):
    feedback: Literal["seen", "reject", "free_text"]
    target: Literal["first_pick", "all_picks", "none"] = "first_pick"
    text: str = ""


class EvalCase(BaseModel):
    id: str
    category: Category
    prompt: str
    gold: Gold
    followups: list[FollowUp] = Field(default_factory=list)
    notes: str = ""


def load_testset(path: Path = Path("eval/testset.jsonl")) -> list[EvalCase]:
    """Parse and validate every line; fail loudly on duplicates or bad rows."""
    cases: list[EvalCase] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(EvalCase.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: invalid test case: {exc}") from exc
    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate test ids: {sorted(dupes)}")
    return cases
