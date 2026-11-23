"""Demo page.

    streamlit run app/streamlit_app.py

Layout (dark theme from .streamlit/config.toml, extra CSS below):
  - Header: title, model in use, "New session".
  - Left: chat. Each answer shows a status pill, the user-facing message
    (conflicts, relaxations) and 2-3 movie cards with a real review quote and
    buttons [I'll watch this] [Seen it] [Not for me]. Free-text feedback
    ("too violent") goes through the chat box. "Full trace" shows every step's JSON.
  - Right: "Agent pipeline" panel that lights up each step live while the agent
    runs (via `MovieAgent.recommend(on_step=...)`), a reasoning log with one line
    per step, and the session memory.
"""

from __future__ import annotations

import html
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.llm import MODES, FakeLLM, LLMError, current_mode, get_client, mode_available  # noqa: E402
from agent.memory import Feedback  # noqa: E402
from agent.orchestrator import MovieAgent, new_memory  # noqa: E402
from agent.schemas import AgentResult, Pick  # noqa: E402
from agent.trace import Trace, TraceEvent  # noqa: E402

POSTER_URL = "https://image.tmdb.org/t/p/w342{}"
# (button label, full prompt). Each one shows off a different feature.
EXAMPLES = [
    ("🎬 Action with my 12-year-old (rating conflict)",
     "Find me a movie that is not fantasy, something exciting and not boring, I have around 2 hours, "
     "no old 90's movies, I will watch it with my 12-year-old son, I like Mission Impossible or John Wick."),
    ("🧸 Animated family night, 6-year-old",
     "A feel-good animated movie for family night with my 6 year old, under 100 minutes."),
    ("🚀 Smart 2010s sci-fi, no horror",
     "Smart sci-fi from the 2010s, I loved Arrival and Interstellar. No horror please."),
    ("💑 Date-night rom-com under 2 hours",
     "A romantic comedy for date night, nothing longer than 2 hours."),
    ("👻 Scary but not gory, recent",
     "I want a scary horror movie but not too gory, from the last 5 years."),
    ("🦸 Like Deadpool, with my 9-year-old",
     "A movie like Deadpool for my 9 year old nephew and me."),
    ("🎠 Like Toy Story, but no animation",
     "No animation please, but something like Toy Story for the family. The kids are 7 and 11."),
    ("🕵️ Dark crime thriller like Se7en",
     "A dark crime thriller like Se7en or Zodiac. I'm an adult, any length is fine."),
    ("🎲 Surprise me", "I'm bored, surprise me."),
    ("⛔ Impossible: G-rated horror under 60 min",
     "A G-rated horror movie released after 2023 that is under 60 minutes."),
]
STATUS_PILL = {  # status -> (css class, label)
    "ok": ("ok", "All picks verified"),
    "relaxed": ("warn", "Verified after loosening a limit"),
    "partial": ("warn", "Only one pick passed verification"),
    "no_results": ("bad", "No movie satisfies every requirement"),
    "error": ("bad", "Error"),
}
# The steps shown in the pipeline panel: (trace step name, label, what it does).
STEPS = [
    ("extract", "Understand", "LLM turns your words into rules (JSON)"),
    ("conflicts", "Conflict check", "Code catches clashes, e.g. an R-rated favourite + a kid"),
    ("filter", "Hard filter", "Drops every movie that breaks a rule"),
    ("retrieve", "Review search", "Embedding search over plots and reviews"),
    ("choose", "Pick & explain", "LLM picks 3 and quotes a review"),
    ("verify", "Verify", "Code re-checks every rule and every quote"),
    ("relax", "Retry", "Re-pick, or loosen one limit (max 2 times)"),
]
BADGE = {"idle": "Idle", "running": "Running", "done": "Done", "warn": "Issues",
         "retry": "Retried", "error": "Failed"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button, .stChatInput textarea {
  font-family: 'Inter', system-ui, sans-serif !important;
}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -0.01em; }

.mn-title { font-size: 1.6rem; font-weight: 700; margin: 0; color: #f2f2f4; }
.mn-sub { color: #8b8b94; font-size: 0.9rem; margin-top: 0.25rem; }
.mn-chip { display: inline-block; font-size: 0.72rem; color: #a9a9b3; border: 1px solid #2a2a31;
  border-radius: 999px; padding: 0.15rem 0.6rem; margin-right: 0.35rem; background: #141418; }
.mn-rule { border: none; border-top: 1px solid #1f1f25; margin: 1rem 0 1.4rem; }

.mn-panel { background: #121215; border: 1px solid #222228; border-radius: 12px;
  padding: 1rem 1.1rem; margin-bottom: 1rem; }
.mn-panel-title { font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: #7d7d87; font-weight: 600; margin-bottom: 0.8rem; }
.mn-step { display: flex; gap: 0.7rem; align-items: flex-start; padding: 0.42rem 0; }
.mn-dot { width: 9px; height: 9px; border-radius: 50%; margin-top: 0.38rem; flex: none; background: #3a3a42; }
.mn-step-body { flex: 1; min-width: 0; }
.mn-step-name { font-size: 0.86rem; font-weight: 600; color: #e6e6ea; }
.mn-step-desc { font-size: 0.74rem; color: #77777f; margin-top: 0.05rem; }
.mn-step-note { font-size: 0.74rem; color: #a7b4ff; margin-top: 0.15rem; }
.mn-badge { font-size: 0.62rem; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 600;
  border-radius: 6px; padding: 0.12rem 0.45rem; border: 1px solid #2c2c33; color: #7d7d87;
  background: #18181c; white-space: nowrap; margin-top: 0.15rem; }
.mn-running .mn-dot { background: #7c9cff; box-shadow: 0 0 0 0 rgba(124,156,255,.6); animation: mn-pulse 1.2s infinite; }
.mn-running .mn-badge { color: #a7b4ff; border-color: #34406e; background: #19203a; }
.mn-done .mn-dot { background: #3ecf8e; }
.mn-done .mn-badge { color: #6ee7b0; border-color: #1f4d39; background: #10241b; }
.mn-warn .mn-dot, .mn-retry .mn-dot { background: #f5b942; }
.mn-warn .mn-badge, .mn-retry .mn-badge { color: #f5c96b; border-color: #5a4518; background: #261e0c; }
.mn-error .mn-dot { background: #f26d6d; }
.mn-error .mn-badge { color: #f59a9a; border-color: #5c2424; background: #2a1111; }
.mn-idle .mn-step-name { color: #9a9aa3; }
@keyframes mn-pulse { 0% { box-shadow: 0 0 0 0 rgba(124,156,255,.55); }
  70% { box-shadow: 0 0 0 7px rgba(124,156,255,0); } 100% { box-shadow: 0 0 0 0 rgba(124,156,255,0); } }

.mn-log { font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 0.72rem; line-height: 1.55;
  color: #b9b9c2; max-height: 260px; overflow-y: auto; }
.mn-log .t { color: #5f5f68; margin-right: 0.5rem; }
.mn-log .s { color: #a7b4ff; margin-right: 0.4rem; }
.mn-log .e { color: #f59a9a; }
.mn-empty { color: #66666f; font-size: 0.8rem; }
.mn-mem { font-size: 0.8rem; color: #b9b9c2; line-height: 1.7; }
.mn-mem b { color: #e6e6ea; font-weight: 600; }

.mn-pill { display: inline-block; font-size: 0.75rem; font-weight: 600; border-radius: 999px;
  padding: 0.2rem 0.7rem; margin-bottom: 0.6rem; border: 1px solid; }
.mn-pill.ok { color: #6ee7b0; border-color: #1f4d39; background: #10241b; }
.mn-pill.warn { color: #f5c96b; border-color: #5a4518; background: #261e0c; }
.mn-pill.bad { color: #f59a9a; border-color: #5c2424; background: #2a1111; }
.mn-meta { color: #8b8b94; font-size: 0.78rem; margin: -0.3rem 0 0.6rem; }
.mn-quote { border-left: 2px solid #7c9cff; padding: 0.1rem 0 0.1rem 0.75rem; color: #c9c9d1;
  font-style: italic; font-size: 0.86rem; margin: 0.6rem 0 0.8rem; }
.mn-quote span { display: block; font-style: normal; color: #77777f; font-size: 0.74rem; margin-top: 0.25rem; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }
.stButton button { border-radius: 9px; }
</style>
"""


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner="Loading movies, review index and search model…")
def load_base() -> MovieAgent:
    """Movies, index and search model: loaded once per server, shared by both modes."""
    return MovieAgent.from_disk(llm=FakeLLM())  # placeholder LLM, replaced in agent_for()


@st.cache_resource(show_spinner=False)
def agent_for(mode: str | None) -> MovieAgent:
    """The agent with the LLM of one mode ("cloud" / "local"); None = whatever .env says."""
    base = load_base()
    llm = get_client(mode=mode) if mode else get_client()
    return MovieAgent(base.movies, base.index, base.embedder, llm, base.config)


@st.cache_data(ttl=20, show_spinner=False)
def available_modes() -> list[str]:
    """Modes this computer can use now. The hosted site has no Ollama, so it only gets cloud."""
    return [m for m in MODES if mode_available(m)[0]]


def init_state() -> None:
    if "mode" not in st.session_state:
        st.session_state.mode = current_mode()  # LLM_MODE in .env; the toggle can change it
    if "memory" not in st.session_state:
        st.session_state.memory = new_memory()
        st.session_state.history = []  # list of {"role", "content", "result", "trace"}
        st.session_state.pipeline = idle_pipeline()
        st.session_state.log = []      # (time, step, text, is_error) for the last run


def idle_pipeline() -> dict[str, dict]:
    return {name: {"status": "idle", "runs": 0, "ms": 0.0, "note": ""} for name, _, _ in STEPS}


# --------------------------------------------------------------------------- #
# Pipeline panel and reasoning log
# --------------------------------------------------------------------------- #

def summarize(agent: MovieAgent, ev: TraceEvent) -> str:
    """One short, human line for what a step did (from its trace output)."""
    o = ev.output or {}
    if ev.error:
        return ev.error[:140]
    if ev.step == "extract":
        req = o.get("request", {})
        if req.get("intent") == "chat":
            return "not a movie request: replying without searching"
        rules = [k for k, v in (req.get("hard") or {}).items() if v not in (None, [], "")]
        age = (req.get("audience") or {}).get("youngest_age")
        parts = [f"{len(rules)} hard rule{'s' * (len(rules) != 1)}" + (f" ({', '.join(rules)})" if rules else "")]
        if age:
            parts.append(f"youngest viewer {age}")
        return " · ".join(parts)
    if ev.step == "conflicts":
        n = len(o.get("conflicts", []))
        cap = (o.get("applied") or {}).get("max_age_rating")
        refs = [r["title"] for r in o.get("matched_refs", [])]
        parts = [f"{n} conflict{'s' * (n != 1)}"]
        if cap:
            parts.append(f"rating cap {cap}")
        if refs:
            parts.append("references: " + ", ".join(refs[:3]))
        return " · ".join(parts)
    if ev.step == "filter":
        return f"{o.get('n_passed', 0):,} of {len(agent.movies):,} movies pass"
    if ev.step == "retrieve":
        top = [c["title"] for c in o.get("candidates", [])[:3]]
        return "top matches: " + ", ".join(top) if top else "no matches"
    if ev.step == "choose":
        titles = dict(zip(agent.movies.movie_id, agent.movies.title))  # not the LLM's spelling
        return "picked " + ", ".join(titles.get(p.get("movie_id"), p.get("title", "?"))
                                     for p in o.get("picks", []))
    if ev.step == "verify":
        failed = o.get("failed", [])
        ok = len(o.get("passed", []))
        if not failed:
            return f"{ok}/{ok} picks pass every check"
        why = "; ".join(f"{f['title']}: {', '.join(f['failed_checks'])}" for f in failed)
        return f"{ok} passed, {len(failed)} rejected ({why})"
    if ev.step == "relax":
        action = o.get("action")
        if action == "relax" and o.get("relaxation"):
            return o["relaxation"].get("message", "loosened one limit")
        return {"rechoose": "asked the LLM to pick again", "give_up": "stopped retrying"}.get(action, str(action))
    return ""


def pipeline_html(pipe: dict[str, dict]) -> str:
    rows = []
    for name, label, desc in STEPS:
        s = pipe[name]
        status = s["status"]
        badge = BADGE[status]
        if status in ("done", "warn", "retry") and s["ms"]:
            badge += f" · {s['ms'] / 1000:.1f}s" if s["ms"] >= 100 else f" · {s['ms']:.0f}ms"
        times = f" ×{s['runs']}" if s["runs"] > 1 else ""
        note = f'<div class="mn-step-note">{html.escape(s["note"])}</div>' if s["note"] else ""
        rows.append(
            f'<div class="mn-step mn-{status}"><div class="mn-dot"></div>'
            f'<div class="mn-step-body"><div class="mn-step-name">{label}{times}</div>'
            f'<div class="mn-step-desc">{desc}</div>{note}</div>'
            f'<div class="mn-badge">{badge}</div></div>'
        )
    return f'<div class="mn-panel"><div class="mn-panel-title">Agent pipeline</div>{"".join(rows)}</div>'


def log_html(log: list[tuple]) -> str:
    if not log:
        body = '<div class="mn-empty">Each step will report here while the agent works.</div>'
    else:
        body = "".join(
            f'<div><span class="t">{t}</span><span class="s">{step}</span>'
            f'<span class="{"e" if err else ""}">{html.escape(text)}</span></div>'
            for t, step, text, err in log
        )
    return f'<div class="mn-panel"><div class="mn-panel-title">Reasoning log</div><div class="mn-log">{body}</div></div>'


def memory_html() -> str:
    mem = st.session_state.memory
    names = mem.shown_titles

    def items(ids) -> str:
        return html.escape(", ".join(names.get(i, str(i)) for i in ids)) or "—"

    return (
        '<div class="mn-panel"><div class="mn-panel-title">Session memory</div><div class="mn-mem">'
        f"<b>Seen:</b> {items(mem.seen_ids)}<br>"
        f"<b>Not for me (movies):</b> {items(mem.rejected_ids)}<br>"
        f"<b>Watching:</b> {items(mem.accepted_ids)}<br>"
        f"<b>Avoiding (from your messages):</b> {html.escape('; '.join(mem.disliked_traits)) or '—'}"
        "</div></div>"
    )


# --------------------------------------------------------------------------- #
# Running the agent
# --------------------------------------------------------------------------- #

def run_agent(agent: MovieAgent, pipe_slot, log_slot, prompt: str | None = None,
              feedback: Feedback | None = None) -> None:
    pipe = idle_pipeline()
    log: list[tuple] = []
    pipe_slot.markdown(pipeline_html(pipe), unsafe_allow_html=True)
    log_slot.markdown(log_html(log), unsafe_allow_html=True)

    def on_step(phase: str, ev: TraceEvent) -> None:
        if ev.step not in pipe:          # "final" / "memory" aren't shown
            return
        s = pipe[ev.step]
        if phase == "start":
            s["status"] = "running"
            s["runs"] += 1
        else:
            text = summarize(agent, ev)
            s["ms"] += ev.latency_ms
            s["note"] = text
            if phase == "error":
                s["status"] = "error"
            elif ev.step == "verify" and (ev.output or {}).get("failed"):
                s["status"] = "warn"
            elif ev.step == "relax" or s["runs"] > 1:
                s["status"] = "retry"
            else:
                s["status"] = "done"
            log.append((datetime.now().strftime("%H:%M:%S"), ev.step, text, phase == "error"))
            log_slot.markdown(log_html(log), unsafe_allow_html=True)
        pipe_slot.markdown(pipeline_html(pipe), unsafe_allow_html=True)

    memory = st.session_state.memory
    if feedback is not None:
        out = agent.handle_feedback(feedback, memory, on_step=on_step)
    else:
        out = agent.recommend(prompt, memory, on_step=on_step)
    if out is None:  # "I'll watch this": nothing to re-run, just answer
        title = memory.shown_titles.get(feedback.movie_id, "it") if feedback else "it"
        st.session_state.history.append({"role": "assistant", "content": (
            f"Enjoy **{title}**! 🍿 I'll leave it out of future suggestions. "
            "Ask again any time for more ideas.")})
        return
    st.session_state.pipeline, st.session_state.log = pipe, log
    result, trace = out
    st.session_state.history.append(
        {"role": "assistant", "content": result.message, "result": result, "trace": trace}
    )


# --------------------------------------------------------------------------- #
# Chat area
# --------------------------------------------------------------------------- #

def render_card(agent: MovieAgent, pick: Pick, key: str, active: bool) -> Feedback | None:
    rows = agent.movies[agent.movies.movie_id == pick.movie_id]
    movie = rows.iloc[0].to_dict() if not rows.empty else {}
    with st.container(border=True):
        if movie.get("poster_path"):
            st.image(POSTER_URL.format(movie["poster_path"]), width="stretch")
        year = movie.get("year")
        st.markdown(f"#### {pick.title}" + (f" ({int(year)})" if pd.notna(year) else ""))
        facts = [", ".join(movie.get("genres", [])),
                 f"{int(movie['runtime_min'])} min" if pd.notna(movie.get("runtime_min")) else None,
                 movie.get("us_certification") if isinstance(movie.get("us_certification"), str)
                 and movie.get("us_certification") else "unrated"]  # missing rating is NaN, not None
        st.markdown(f'<div class="mn-meta">{html.escape(" · ".join(f for f in facts if f))}</div>',
                    unsafe_allow_html=True)
        st.write(pick.reason)
        chunk = agent.index.chunk(pick.quote_chunk_id) or {}
        author = chunk.get("review_author")
        source = f"<span>— {html.escape(author)}, TMDB review</span>" if author else ""
        st.markdown(f'<div class="mn-quote">“{html.escape(pick.quote)}”{source}</div>',
                    unsafe_allow_html=True)
        if not active:
            return None
        if st.button("🍿 I'll watch this", key=f"w{key}", width="stretch", type="primary"):
            return Feedback(kind="accept", movie_id=pick.movie_id)
        c1, c2 = st.columns(2)
        if c1.button("👀 Seen it", key=f"s{key}", width="stretch"):
            return Feedback(kind="seen", movie_id=pick.movie_id)
        if c2.button("👎 Not for me", key=f"r{key}", width="stretch"):
            return Feedback(kind="reject", movie_id=pick.movie_id)
    return None


def render_result(agent: MovieAgent, result: AgentResult, turn: int, active: bool) -> Feedback | None:
    """Show status, message and cards; return feedback if a card button was clicked."""
    if result.status == "chat":  # small talk: a plain reply, no cards
        st.markdown(result.message)
        return None
    cls, label = STATUS_PILL.get(result.status, ("warn", result.status))
    st.markdown(f'<span class="mn-pill {cls}">{label}</span>', unsafe_allow_html=True)
    if result.message:
        (st.warning if result.status in ("partial", "no_results", "error") else st.info)(result.message)
    clicked = None
    if result.picks:
        cols = st.columns(len(result.picks))
        for col, pick in zip(cols, result.picks):
            with col:
                fb = render_card(agent, pick, key=f"{turn}_{pick.movie_id}", active=active)
                clicked = clicked or fb
    return clicked


def render_trace(trace: Trace) -> None:
    t = trace.totals
    st.caption(f"{t.llm_calls} LLM calls · {t.input_tokens + t.output_tokens:,} tokens · "
               f"{t.latency_ms / 1000:.1f} s · {t.retries} retries · {t.relaxations} relaxations")
    rows = []
    for e in trace.events:
        summary = {k: v for k, v in e.output.items() if k not in ("request", "picks", "applied")}
        rows.append({
            "step": ("🔁 " if e.attempt else "") + e.step,
            "attempt": e.attempt,
            "ms": e.latency_ms,
            "tokens": (e.llm.input_tokens + e.llm.output_tokens) if e.llm else None,
            "summary": json.dumps(summary, default=str)[:160],
            "error": e.error or "",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for i, e in enumerate(trace.events):
        st.markdown(f"`{i + 1}. {e.step}` attempt {e.attempt} — {e.latency_ms:.0f} ms")
        st.json(e.model_dump(mode="json"), expanded=False)


def header(agent: MovieAgent, modes: list[str]) -> None:
    left, right = st.columns([4, 1.4], vertical_alignment="bottom")
    n_reviews = int((agent.index.chunks.source == "review").sum())
    left.markdown(
        '<div class="mn-title">🎬 Movie Night Agent</div>'
        '<div class="mn-sub">Describe your movie night. Every pick is checked against your rules, '
        "and every quote comes from a real review.</div>"
        f'<div style="margin-top:.6rem"><span class="mn-chip">{html.escape(agent.llm.provider)} · '
        f"{html.escape(agent.llm.model)}</span>"
        f'<span class="mn-chip">{len(agent.movies):,} movies</span>'
        f'<span class="mn-chip">{n_reviews:,} review chunks</span></div>',
        unsafe_allow_html=True,
    )
    mode = st.session_state.mode
    if len(modes) > 1 and mode in modes:  # both set up on this computer: offer the switch
        choice = right.segmented_control(
            "Model", options=modes, format_func=lambda m: MODES[m]["label"], default=mode,
            key="mode_pick", label_visibility="collapsed", width="stretch",
            help="Cloud is fast (about 5-20 s). Local runs on this computer, free and private, "
                 "but slower (about 1-2 min). Your conversation is kept when you switch.")
        if choice and choice != mode:
            st.session_state.mode = choice
            st.rerun()
    if right.button("New session", width="stretch"):
        keep = st.session_state.get("mode")
        st.session_state.clear()
        st.session_state.mode = keep
        st.rerun()
    st.markdown('<hr class="mn-rule">', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Movie Night Agent", page_icon="🎬", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    modes = available_modes()
    if st.session_state.mode not in modes and modes:
        st.session_state.mode = modes[0]  # e.g. no Gemini key yet but Ollama is running
    try:
        agent = agent_for(st.session_state.mode if st.session_state.mode in MODES else None)
    except FileNotFoundError as exc:
        st.error(f"Data not found ({exc}). Run `python -m data.fetch_tmdb` and `python -m data.build_index` first.")
        return
    except LLMError as exc:
        st.error(f"The model isn't set up yet: {exc}. See the README, section \"Running it yourself\".")
        return

    header(agent, modes)
    chat, side = st.columns([2.3, 1], gap="large")

    with side:
        pipe_slot = st.empty()
        log_slot = st.empty()
        pipe_slot.markdown(pipeline_html(st.session_state.pipeline), unsafe_allow_html=True)
        log_slot.markdown(log_html(st.session_state.log), unsafe_allow_html=True)
        st.markdown(memory_html(), unsafe_allow_html=True)
        if st.session_state.memory.disliked_traits and st.button("Forget what I said to avoid",
                                                                 width="stretch"):
            st.session_state.memory.clear_dislikes()
            st.rerun()
        st.caption("Requests are logged for our course project. Please don't type personal information.")

    example = None
    feedback = None
    history = st.session_state.history
    with chat:
        if not history:  # welcome screen
            st.markdown("**Try one of these, or type your own request below.** After an answer you can "
                        "reply naturally: *too violent*, *something shorter*, *I've seen Inside Out*. "
                        "Everything you say is remembered until you start a new session.")
            cols = st.columns(2)
            for i, (label, ex) in enumerate(EXAMPLES):
                if cols[i % 2].button(label, key=f"main_ex{i}", help=ex, width="stretch"):
                    example = ex
        # card buttons stay active on the latest real answer, even after "thanks" or "hi"
        last_answer = max((i for i, h in enumerate(history)
                           if "result" in h and h["result"].status != "chat"), default=-1)
        for i, h in enumerate(history):
            with st.chat_message(h["role"]):
                if "result" not in h:  # user message, or a plain assistant note
                    st.markdown(h["content"])
                    continue
                fb = render_result(agent, h["result"], turn=i, active=(i == last_answer))
                feedback = feedback or fb
                if h["result"].status != "chat":
                    with st.expander("Full trace (JSON)"):
                        render_trace(h["trace"])

    prompt = st.chat_input("e.g. something funny under 2 hours for me and my 10-year-old… or 'too violent'")
    prompt = prompt or example
    if feedback is not None:
        label = {"accept": "🍿 I'll watch", "seen": "👀 Seen it", "reject": "👎 Not for me"}[feedback.kind]
        title = st.session_state.memory.shown_titles.get(feedback.movie_id, "")
        history.append({"role": "user", "content": f"{label}: {title}"})
    elif prompt:
        history.append({"role": "user", "content": prompt})
    else:
        return
    with chat:
        with st.chat_message("user"):
            st.write(history[-1]["content"])
        with st.chat_message("assistant"):
            st.caption("Working through the pipeline →")
    run_agent(agent, pipe_slot, log_slot, prompt=None if feedback else prompt, feedback=feedback)
    st.rerun()


main()
