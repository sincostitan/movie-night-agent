"""Demo page.

    streamlit run app/streamlit_app.py

Layout:
  - Sidebar: model in use, catalogue info, example prompts, session memory, "New session".
  - Main: chat history; each answer shows the user-facing message (conflicts,
    relaxations) and 2-3 result cards.
  - Each card: poster, title (year), genres, runtime, rating, reason, the
    review quote, and buttons [Watch this] [Seen it] [Not for me].
  - Free-text feedback goes through the chat box ("too violent").
  - Expander "Agent trace": one row per step (step, attempt, latency, tokens,
    short output), with the full JSON per step. Retries and relaxations are highlighted.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.memory import Feedback  # noqa: E402
from agent.orchestrator import MovieAgent, new_memory  # noqa: E402
from agent.schemas import AgentResult, Pick  # noqa: E402
from agent.trace import Trace  # noqa: E402

POSTER_URL = "https://image.tmdb.org/t/p/w342{}"
COMMENTS_FILE = Path(__file__).resolve().parents[1] / "feedback" / "comments.jsonl"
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
STATUS_LABEL = {
    "ok": "✅ All picks verified",
    "relaxed": "🟡 Verified after loosening a constraint",
    "partial": "🟠 Only one pick passed verification",
    "no_results": "⛔ No movie satisfies every requirement",
    "error": "❌ Error",
}


@st.cache_resource(show_spinner="Loading movies, index and embedding model…")
def load_agent() -> MovieAgent:
    """Load data, index, embedder and LLM client once per server process."""
    return MovieAgent.from_disk()


def init_state() -> None:
    if "memory" not in st.session_state:
        st.session_state.memory = new_memory()
        st.session_state.history = []  # list of {"role", "content", "result", "trace"}


def run_agent(agent: MovieAgent, prompt: str | None = None, feedback: Feedback | None = None) -> None:
    memory = st.session_state.memory
    with st.spinner("Thinking… (local model, usually 30-90 seconds)"):
        if feedback is not None:
            out = agent.handle_feedback(feedback, memory)
        else:
            out = agent.recommend(prompt, memory)
    if out is None:
        st.toast("Enjoy the movie! 🍿")
        return
    result, trace = out
    st.session_state.history.append(
        {"role": "assistant", "content": result.message, "result": result, "trace": trace}
    )


def render_card(agent: MovieAgent, pick: Pick, key: str, active: bool) -> Feedback | None:
    rows = agent.movies[agent.movies.movie_id == pick.movie_id]
    movie = rows.iloc[0].to_dict() if not rows.empty else {}
    with st.container(border=True):
        if movie.get("poster_path"):
            st.image(POSTER_URL.format(movie["poster_path"]), width="stretch")
        year = movie.get("year")
        st.markdown(f"### {pick.title}" + (f" ({int(year)})" if pd.notna(year) else ""))
        facts = [", ".join(movie.get("genres", [])),
                 f"{int(movie['runtime_min'])} min" if pd.notna(movie.get("runtime_min")) else None,
                 movie.get("us_certification") or "unrated"]
        st.caption(" · ".join(f for f in facts if f))
        st.write(pick.reason)
        chunk = agent.index.chunk(pick.quote_chunk_id) or {}
        author = chunk.get("review_author")
        st.markdown(f"> “{pick.quote}”" + (f"  \n> — *{author}*, TMDB review" if author else ""))
        if not active:
            return None
        if st.button("🍿 I'll watch this", key=f"w{key}", width="stretch"):
            return Feedback(kind="accept", movie_id=pick.movie_id)
        if st.button("👀 Seen it", key=f"s{key}", width="stretch"):
            return Feedback(kind="seen", movie_id=pick.movie_id)
        if st.button("👎 Not for me", key=f"r{key}", width="stretch"):
            return Feedback(kind="reject", movie_id=pick.movie_id)
    return None


def render_result(agent: MovieAgent, result: AgentResult, turn: int, active: bool) -> Feedback | None:
    """Show message + cards; return feedback if a card button was clicked."""
    st.markdown(f"**{STATUS_LABEL.get(result.status, result.status)}**")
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
    st.markdown(
        f"**{t.llm_calls} LLM calls · {t.input_tokens + t.output_tokens:,} tokens · "
        f"{t.latency_ms / 1000:.1f} s · {t.retries} retries · {t.relaxations} relaxations**"
    )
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


def sidebar(agent: MovieAgent) -> str | None:
    with st.sidebar:
        st.header("🎬 Movie Night Agent")
        st.caption(f"LLM: `{agent.llm.provider} / {agent.llm.model}`  \n"
                   f"Catalogue: {len(agent.movies):,} movies, "
                   f"{int((agent.index.chunks.source == 'review').sum()):,} review chunks")
        if st.button("🆕 New session", width="stretch"):
            st.session_state.clear()
            st.rerun()
        st.subheader("Try an example")
        chosen = None
        st.caption("Click one, or type your own below. After an answer you can type "
                   "feedback like \"too violent\" or \"something shorter\".")
        for i, (label, ex) in enumerate(EXAMPLES):
            if st.button(label, key=f"ex{i}", help=ex, width="stretch"):
                chosen = ex
        mem = st.session_state.memory
        st.subheader("Session memory")
        names = mem.shown_titles
        st.write("**Seen:**", ", ".join(names.get(i, str(i)) for i in mem.seen_ids) or "—")
        st.write("**Not for me:**", ", ".join(names.get(i, str(i)) for i in mem.rejected_ids) or "—")
        st.write("**Watching:**", ", ".join(names.get(i, str(i)) for i in mem.accepted_ids) or "—")
        st.write("**Dislikes:**", "; ".join(mem.disliked_traits) or "—")
        comment_box()
    return chosen


def comment_box() -> None:
    """Lets testers leave a rating + comment. Saved on the computer running the app."""
    st.subheader("💬 Leave a comment")
    with st.form("comment", clear_on_submit=True):
        rating = st.slider("How good were the recommendations?", 1, 5, 4)
        text = st.text_area("What did you like or not like?", placeholder="Optional")
        name = st.text_input("Your name", placeholder="Optional")
        if st.form_submit_button("Send comment", width="stretch"):
            history = st.session_state.history
            last = next((h for h in reversed(history) if h["role"] == "assistant"), None)
            last_prompt = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
            entry = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "session_id": st.session_state.memory.session_id,
                "name": name.strip(),
                "rating": rating,
                "comment": text.strip(),
                "last_prompt": last_prompt,
                "last_picks": [p.title for p in last["result"].picks] if last else [],
                "n_turns": len(history),
            }
            COMMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with COMMENTS_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            st.success("Thanks! Your comment was saved.")


def main() -> None:
    st.set_page_config(page_title="Movie Night Agent", page_icon="🎬", layout="wide",
                       initial_sidebar_state="expanded")
    init_state()
    try:
        agent = load_agent()
    except FileNotFoundError as exc:
        st.error(f"Data not found ({exc}). Run `python -m data.fetch_tmdb` and `python -m data.build_index` first.")
        return

    example = sidebar(agent)
    st.title("What should we watch tonight?")
    st.caption("Describe your movie night. Every pick is checked against your rules, "
               "and every quote comes from a real review. Requests and comments are saved on the "
               "computer hosting this demo for our course project.")

    history = st.session_state.history
    if not history:  # welcome screen: examples in the main area too (sidebar is hidden on phones)
        st.markdown("**Try one of these, or type your own request below:**")
        cols = st.columns(2)
        for i, (label, ex) in enumerate(EXAMPLES):
            if cols[i % 2].button(label, key=f"main_ex{i}", help=ex, width="stretch"):
                example = ex
    last_assistant = max((i for i, h in enumerate(history) if h["role"] == "assistant"), default=-1)
    feedback = None
    for i, h in enumerate(history):
        with st.chat_message(h["role"]):
            if h["role"] == "user":
                st.write(h["content"])
                continue
            fb = render_result(agent, h["result"], turn=i, active=(i == last_assistant))
            feedback = feedback or fb
            with st.expander("🔍 Agent trace"):
                render_trace(h["trace"])

    prompt = st.chat_input("e.g. something funny under 2 hours for me and my 10-year-old… or 'too violent'")
    prompt = prompt or example
    if feedback is not None:
        label = {"accept": "🍿 I'll watch", "seen": "👀 Seen it", "reject": "👎 Not for me"}[feedback.kind]
        title = st.session_state.memory.shown_titles.get(feedback.movie_id, "")
        history.append({"role": "user", "content": f"{label}: {title}"})
        with st.chat_message("user"):
            st.write(history[-1]["content"])
        run_agent(agent, feedback=feedback)
        st.rerun()
    elif prompt:
        history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        run_agent(agent, prompt=prompt)
        st.rerun()


main()
