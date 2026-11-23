"""Step 7 — session memory: what the user has seen, liked and disliked.

Lives in Streamlit `st.session_state` for the demo and in a plain object for
the eval runner. Optional JSON save/load is there for debugging only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agent.schemas import AgentResult, ExtractedRequest

FeedbackKind = Literal["accept", "seen", "reject", "free_text"]


class Feedback(BaseModel):
    kind: FeedbackKind
    movie_id: int | None = None
    text: str = Field("", description='e.g. "too violent", "something funnier"')


class Turn(BaseModel):
    prompt: str
    result: AgentResult | None = None
    feedback: list[Feedback] = Field(default_factory=list)


class SessionMemory(BaseModel):
    session_id: str
    seen_ids: set[int] = Field(default_factory=set)
    rejected_ids: set[int] = Field(default_factory=set)
    accepted_ids: set[int] = Field(default_factory=set)
    disliked_traits: list[str] = Field(default_factory=list)
    last_request: ExtractedRequest | None = None
    turns: list[Turn] = Field(default_factory=list)

    shown_titles: dict[int, str] = Field(default_factory=dict)

    def add_feedback(self, fb: Feedback) -> None:
        """Update the id sets / traits from one piece of feedback."""
        if fb.kind == "seen" and fb.movie_id is not None:
            self.seen_ids.add(fb.movie_id)
        elif fb.kind == "reject" and fb.movie_id is not None:
            self.rejected_ids.add(fb.movie_id)
            if fb.text:
                self.disliked_traits.append(fb.text)
        elif fb.kind == "accept" and fb.movie_id is not None:
            self.accepted_ids.add(fb.movie_id)
        elif fb.kind == "free_text" and fb.text.strip():
            self.disliked_traits.append(fb.text.strip())
        if self.turns:
            self.turns[-1].feedback.append(fb)

    def clear_dislikes(self) -> None:
        """Forget typed dislikes, also in the remembered request (otherwise the next
        extraction would copy them back from the context)."""
        self.disliked_traits.clear()
        if self.last_request is not None:
            self.last_request.soft.avoid = []

    def last_recommendation_prompt(self) -> str | None:
        """Prompt of the latest turn that asked for movies (skips small talk like "thanks")."""
        for turn in reversed(self.turns):
            if turn.result is None or turn.result.status != "chat":
                return turn.prompt.split("\n\nFeedback on the last suggestions:")[0]
        return None

    def exclude_ids(self) -> set[int]:
        """Movies that must never be recommended again this session."""
        return self.seen_ids | self.rejected_ids | self.accepted_ids

    def as_prompt_context(self) -> str:
        """Short text block for the extract/choose prompts: previous constraints,
        disliked traits, titles already shown."""
        if self.last_request is None and not self.disliked_traits and not self.exclude_ids():
            return ""
        lines = ["Context from earlier in this conversation:"]
        if self.last_request is not None:
            lines.append("- Previous extracted request. If the new message is a follow-up "
                         "(\"too violent\", \"something shorter\", \"seen it\"), start from this and "
                         "update it. If it is a completely new request, ignore it: "
                         + self.last_request.model_dump_json(exclude_defaults=True))
        if self.disliked_traits:
            lines.append("- User feedback / dislikes: " + "; ".join(self.disliked_traits))
        def titles(ids: set[int]) -> str:
            return ", ".join(self.shown_titles.get(i, str(i)) for i in sorted(ids))
        if self.seen_ids:
            lines.append("- Already seen: " + titles(self.seen_ids))
        if self.rejected_ids:
            lines.append("- Rejected: " + titles(self.rejected_ids))
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SessionMemory":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
