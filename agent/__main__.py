"""Quick command-line run, without the web page:

    python -m agent "a funny movie under 2 hours for me and my 10 year old"
"""

from __future__ import annotations

import sys

from agent.orchestrator import MovieAgent, new_memory


def main() -> None:
    prompt = " ".join(sys.argv[1:]) or input("What do you want to watch? ")
    agent = MovieAgent.from_disk()
    result, trace = agent.recommend(prompt, new_memory())
    print(f"\nstatus: {result.status}")
    if result.message:
        print(result.message)
    for p in result.picks:
        print(f"\n* {p.title}\n  {p.reason}\n  \"{p.quote}\"")
    t = trace.totals
    print(f"\n[{t.llm_calls} LLM calls, {t.input_tokens + t.output_tokens} tokens, "
          f"{t.latency_ms / 1000:.1f}s, {t.retries} retries, trace {trace.trace_id}]")


if __name__ == "__main__":
    main()
