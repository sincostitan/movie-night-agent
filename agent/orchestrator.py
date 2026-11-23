"""The agent loop. Wires steps 1-7 together; contains no step logic itself.

    extract -> conflicts -> [filter -> retrieve -> choose -> verify] -> result
                                 ^                              |
                                 |---- relax / rechoose <-------|  (max 2 retries)
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from agent import relax as relax_policy
from agent.choose import choose
from agent.conflicts import lookup_titles, resolve
from agent.extract import extract
from agent.filter import hard_filter
from agent.llm import LLMClient, RateLimitError, get_client, human_wait
from agent.memory import Feedback, SessionMemory, Turn
from agent.retrieve import ChunkIndex, Embedder, retrieve
from agent.schemas import AgentResult, Candidate, Conflict, Pick, PickCheck, Relaxation
from agent.trace import Trace, TraceEvent, Tracer
from agent.verify import MIN_VALID_PICKS, verify

log = logging.getLogger(__name__)


def load_movies(path: Path = Path("data/movies.parquet")) -> pd.DataFrame:
    """Read the movie table; list columns come back from parquet as numpy arrays,
    so turn them into plain lists once here."""
    movies = pd.read_parquet(path)
    for col in ("genres", "keywords"):
        if col in movies:
            movies[col] = movies[col].map(lambda v: [] if v is None else list(v))
    return movies


@dataclass
class AgentConfig:
    shortlist_k: int = 10
    snippets_per_movie: int = 2
    max_retries: int = 2
    use_verifier: bool = True   # False = ablation "agent_no_verifier" for the eval
    trace_dir: Path | None = Path("traces")
    raise_rate_limits: bool = False  # True in the eval: stop the run instead of scoring an error


class MovieAgent:
    def __init__(
        self,
        movies: pd.DataFrame,
        index: ChunkIndex,
        embedder: Embedder,
        llm: LLMClient,
        config: AgentConfig | None = None,
    ) -> None:
        self.movies = movies.reset_index(drop=True)
        self.index = index
        self.embedder = embedder
        self.llm = llm
        self.config = config or AgentConfig()

    @classmethod
    def from_disk(cls, data_dir: Path = Path("data"), config: AgentConfig | None = None,
                  llm: LLMClient | None = None) -> "MovieAgent":
        """Load movies.parquet + index and build the LLM client from `.env`."""
        movies = load_movies(data_dir / "movies.parquet")
        index = ChunkIndex.load(data_dir / "index")
        return cls(movies, index, Embedder(), llm or get_client(), config)

    @property
    def system_name(self) -> str:
        return "agent" if self.config.use_verifier else "agent_no_verifier"

    # ------------------------------------------------------------------ #

    def recommend(
        self, prompt: str, memory: SessionMemory, request_id: str | None = None,
        on_step: Callable[[str, TraceEvent], None] | None = None,
    ) -> tuple[AgentResult, Trace]:
        """Run the full loop once. Never raises on LLM failures: returns
        status="error" with the trace so the demo and eval can show what happened.

        `on_step(phase, event)` is called as each step starts and ends (the demo
        uses it to light up its pipeline panel live)."""
        tracer = Tracer(prompt, system=self.system_name, session_id=memory.session_id,
                        request_id=request_id, on_event=on_step)
        try:
            result = self._run(prompt, memory, tracer)
        except RateLimitError as exc:
            if self.config.raise_rate_limits:
                raise
            result = AgentResult(
                status="error",
                message=("The free cloud model has reached its usage limit. Please try again in "
                         f"{human_wait(exc.retry_after_s)}." + (" (The daily quota ran out.)" if exc.daily else "")))
        except Exception as exc:  # noqa: BLE001 - surface any failure in the trace/UI
            log.exception("agent run failed")
            # short, readable message for the page; the full error is in the trace and the log
            detail = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
            result = AgentResult(status="error", message=(
                "Sorry, something went wrong on my side. Please try again, or rephrase the "
                f"request. (Details: {detail})"))
        self._remember_dislikes(memory)
        result.trace_id = tracer.trace.trace_id
        with tracer.step("final") as ev:
            ev.output = {"status": result.status, "picks": [p.movie_id for p in result.picks]}
        trace = tracer.finish(result)
        memory.turns.append(Turn(prompt=prompt, result=result))
        for p in result.picks:
            memory.shown_titles[p.movie_id] = p.title
        if self.config.trace_dir:
            Tracer.append_jsonl(trace, self.config.trace_dir / f"{date.today().isoformat()}.jsonl")
        return result, trace

    def _run(self, prompt: str, memory: SessionMemory, tracer: Tracer) -> AgentResult:
        cfg = self.config
        if (reply := small_talk_reply(prompt)) is not None:
            return AgentResult(status="chat", message=reply)
        request = extract(prompt, self.llm, tracer, memory)
        if request.intent == "chat":
            # keep memory.last_request: "thanks" must not erase the earlier movie request
            return AgentResult(status="chat", message=request.reply.strip() or CHAT_HELP)
        memory.last_request = request
        self._remember_seen(request.seen_titles, memory)
        res = resolve(request, self.movies, tracer)
        applied = res.applied
        refs = lookup_titles(request.soft.similar_to, self.movies)
        exclude = memory.exclude_ids() | set(res.reference_ids)

        relaxations: list[Relaxation] = []
        feedback: list[PickCheck] | None = None
        passed: list[Pick] = []
        candidates: list[Candidate] = []
        attempt = 0
        max_retries = cfg.max_retries if cfg.use_verifier else 0
        filtered = None

        while True:
            if filtered is None:
                filtered = hard_filter(self.movies, applied, exclude, tracer, attempt=attempt)
                candidates = retrieve(request, filtered, self.index, self.embedder, tracer, refs=refs,
                                      k=cfg.shortlist_k, snippets_per_movie=cfg.snippets_per_movie,
                                      attempt=attempt)
            report = None
            if len(candidates) >= MIN_VALID_PICKS or (candidates and attempt >= max_retries):
                output = choose(prompt, request, candidates, self.llm, tracer, memory, feedback,
                                attempt=attempt)
                if not cfg.use_verifier:
                    passed = list(output.picks)
                    break
                report = verify(output, candidates, self.movies, applied, tracer, memory, attempt=attempt)
                # keep every verified pick across attempts (constraints only get looser)
                have = {p.movie_id for p in passed}
                passed += [p for p in report.passed if p.movie_id not in have]
                if len(passed) >= MIN_VALID_PICKS:
                    break

            action = relax_policy.next_action(len(candidates), report, attempt, max_retries)
            if action == "relax":
                step = relax_policy.relax_once(applied, relaxations)
                if step is None:
                    action = "rechoose" if len(candidates) >= MIN_VALID_PICKS else "give_up"
                else:
                    applied, relaxation = step
                    relaxations.append(relaxation)
                    filtered = None  # re-filter with the relaxed constraints
                    feedback = None
            if action == "rechoose":
                feedback = report.failed if report else None
            with tracer.step("relax", attempt=attempt + 1) as ev:
                ev.output = {"action": action,
                             "relaxation": relaxations[-1].model_dump() if action == "relax" else None}
            if action == "give_up":
                break
            attempt += 1

        return self._build_result(request, res.conflicts, applied, relaxations,
                                  self._catalogue_titles(passed[:3]))

    def _remember_seen(self, titles: list[str], memory: SessionMemory) -> None:
        """Typed "I've seen X" works like the Seen it button (closest catalogue match)."""
        for _, row in lookup_titles(titles, self.movies, per_title=1).iterrows():
            memory.seen_ids.add(int(row.movie_id))
            memory.shown_titles.setdefault(int(row.movie_id), row.title)

    @staticmethod
    def _remember_dislikes(memory: SessionMemory) -> None:
        """Keep what the user said to avoid ("too violent", "not gory") for the rest of
        the session, so later requests still avoid it and the page can show it."""
        if memory.last_request is None:
            return
        known = {t.lower() for t in memory.disliked_traits}
        for trait in memory.last_request.soft.avoid:
            if trait.strip() and trait.strip().lower() not in known:
                memory.disliked_traits.append(trait.strip())
                known.add(trait.strip().lower())

    def _catalogue_titles(self, picks: list[Pick]) -> list[Pick]:
        """Show the catalogue's own title, not the LLM's copy of it (which sometimes
        adds the year, e.g. "xXx (2002)", so the page would show the year twice)."""
        titles = dict(zip(self.movies.movie_id, self.movies.title))
        return [p.model_copy(update={"title": titles[p.movie_id]}) if p.movie_id in titles else p
                for p in picks]

    @staticmethod
    def _build_result(request, conflicts: list[Conflict], applied, relaxations: list[Relaxation],
                      picks: list[Pick]) -> AgentResult:
        notes = [f"{c.message} {c.resolution}" for c in conflicts]
        notes += [r.message for r in relaxations]
        if len(picks) >= MIN_VALID_PICKS:
            status = "relaxed" if relaxations else "ok"
        elif picks:
            status = "partial"
            notes.append("I could only find one movie that passes every check.")
        else:
            status = "no_results"
            notes.append("I couldn't find a movie in my catalogue that satisfies all of your "
                         "requirements. Try loosening one (runtime, years or genre).")
        return AgentResult(status=status, picks=picks, message="\n".join(notes), request=request,
                           applied=applied, conflicts=conflicts, relaxations=relaxations)

    # ------------------------------------------------------------------ #

    def handle_feedback(
        self, feedback: Feedback, memory: SessionMemory,
        on_step: Callable[[str, TraceEvent], None] | None = None,
    ) -> tuple[AgentResult, Trace] | None:
        """Store feedback; for "seen"/"reject"/"free_text" re-run `recommend`
        with the previous prompt plus the feedback. "accept" just records it."""
        memory.add_feedback(feedback)
        last_prompt = memory.last_recommendation_prompt()
        if feedback.kind == "accept" or last_prompt is None:
            return None
        note = {
            "seen": f"I've already seen {memory.shown_titles.get(feedback.movie_id, 'one of them')}.",
            "reject": f"Not {memory.shown_titles.get(feedback.movie_id, 'that one')}. {feedback.text}".strip(),
            "free_text": feedback.text,
        }[feedback.kind]
        return self.recommend(f"{last_prompt}\n\nFeedback on the last suggestions: {note}", memory,
                              on_step=on_step)


CHAT_HELP = ("I'm a movie recommender. Tell me who is watching, how much time you have and what "
             "you're in the mood for, e.g. \"a funny movie under 2 hours with my 10-year-old\".")
_GREETING = re.compile(r"(hi+|hello+|hey+|hiya|yo|sup|good (morning|afternoon|evening)|"
                       r"how are you( doing)?|what'?s up)( there| agent)?")
_THANKS = re.compile(r"(thanks?( you)?( so much| a lot)?|thx|ty|cheers|ok(ay)?|cool|nice|great|"
                     r"perfect|awesome|got it)")
_BYE = re.compile(r"(bye+|goodbye|good night|see (you|ya)|cya)")


def small_talk_reply(prompt: str) -> str | None:
    """Answer plain greetings / thanks / goodbyes in code, without an LLM call.

    Only whole-message matches ("hi", "thanks!", "ok bye" is not matched), so
    anything that might be a request still goes through the agent, where the
    extract step can still label it "chat".
    """
    text = re.sub(r"[^\w\s']", " ", prompt.lower()).strip()
    text = re.sub(r"\s+", " ", text)
    if not text:
        return CHAT_HELP
    if _GREETING.fullmatch(text):
        return "Hi! " + CHAT_HELP
    if _THANKS.fullmatch(text):
        return ("You're welcome! Enjoy the movie 🍿 Tell me if you want more ideas, "
                "or describe a different movie night.")
    if _BYE.fullmatch(text):
        return "Bye, enjoy your movie night! 🍿"
    return None


def new_memory() -> SessionMemory:
    return SessionMemory(session_id=uuid.uuid4().hex[:12])
