"""Print the demo conversations saved in traces/, grouped by session.

    python scripts/show_conversations.py               all days
    python scripts/show_conversations.py 2026-11-08    one day (UTC date of the file)

Eval runs (which have a test-set id) are skipped. Times are shown in local time.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

TRACES = Path(__file__).resolve().parents[1] / "traces"
FEEDBACK_MARK = "Feedback on the last suggestions:"


def main() -> None:
    day = sys.argv[1] if len(sys.argv) > 1 else "*"
    sessions: dict[str, list[dict]] = {}
    for path in sorted(TRACES.glob(f"{day}.jsonl")):
        for line in path.open(encoding="utf-8"):
            t = json.loads(line)
            if t.get("request_id"):
                continue
            sessions.setdefault(t.get("session_id") or "?", []).append(t)
    if not sessions:
        print(f"No conversations found in {TRACES}/{day}.jsonl")
        return
    for sid, turns in sorted(sessions.items(), key=lambda kv: kv[1][0]["started_at"]):
        start = datetime.fromisoformat(turns[0]["started_at"]).astimezone()
        print(f"\n=== session {sid} · {start:%Y-%m-%d %H:%M} · {len(turns)} turns")
        for t in turns:
            when = datetime.fromisoformat(t["started_at"]).astimezone()
            prompt = t["user_prompt"]
            if FEEDBACK_MARK in prompt:
                prompt = "(feedback) " + prompt.split(FEEDBACK_MARK, 1)[1].strip()
            result = t.get("result") or {}
            picks = ", ".join(p["title"] for p in result.get("picks", [])) or "-"
            print(f"[{when:%H:%M}] {prompt}")
            print(f"        -> {result.get('status', '?')}: {picks}")


if __name__ == "__main__":
    main()
