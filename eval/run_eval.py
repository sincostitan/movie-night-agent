"""Run the test set through each system and write metrics.

    python -m eval.run_eval --systems agent,agent_no_verifier,baseline
    python -m eval.run_eval --systems agent --ids s001,s005 --no-judge

Writes eval/results/<timestamp>/:
    config.json      provider, model, judge model, data snapshot hash, args
    traces.jsonl     every Trace
    picks.csv        one row per recommended movie (PickRecord)
    per_request.csv  one row per (system, case)
    summary.csv      aggregate table (the report's results table)
    summary.md       same table as markdown, pasted into README / report

Systems:
    agent              full loop
    agent_no_verifier  same pipeline, verifier + retries off (ablation)
    baseline           eval/baseline.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from agent.llm import Message
from agent.memory import Feedback
from agent.orchestrator import AgentConfig, MovieAgent, new_memory
from agent.trace import Trace, Tracer
from eval.baseline import run_baseline
from eval.dataset import EvalCase, load_testset
from eval.judge import judge_client, judge_pick
from eval.metrics import Catalogue, PickRecord, aggregate, make_record, records_frame, score_request

SYSTEMS = ("agent", "agent_no_verifier", "baseline")
RESULTS_DIR = Path("eval/results")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def run_agent_case(agent: MovieAgent, case: EvalCase, cat: Catalogue):
    memory = new_memory()
    result, trace = agent.recommend(case.prompt, memory, request_id=case.id)
    traces, records = [trace], []
    applied_first = next((e.output.get("applied") for e in trace.events if e.step == "conflicts"), None)

    def add(res, turn):
        for p in res.picks:
            records.append(make_record(cat, case, agent.system_name, turn, p.title, None, p.movie_id,
                                       p.quote, applied=res.applied,
                                       disclosed_relaxation=bool(res.relaxations)))

    add(result, 0)
    followup_ok = None
    prev, excluded = result, set()
    for turn, fu in enumerate(case.followups, start=1):
        target = prev.picks[0].movie_id if (fu.target == "first_pick" and prev.picks) else None
        if fu.feedback in ("seen", "reject") and target is not None:
            excluded.add(target)
        out = agent.handle_feedback(Feedback(kind=fu.feedback, movie_id=target, text=fu.text), memory)
        if out is None:
            continue
        prev, t = out
        traces.append(t)
        add(prev, turn)
        ok = not ({p.movie_id for p in prev.picks} & excluded) and bool(prev.picks)
        followup_ok = ok if followup_ok is None else (followup_ok and ok)
    detected = [c.kind for c in result.conflicts]
    return records, traces, result.status, detected, applied_first, followup_ok


def run_baseline_case(llm, case: EvalCase, cat: Catalogue):
    records, traces = [], []
    out, trace = run_baseline(case.prompt, llm, request_id=case.id)
    traces.append(trace)

    def add(o, turn):
        for p in (o.picks if o else []):
            records.append(make_record(cat, case, "baseline", turn, p.title, p.year, None, p.quote))

    add(out, 0)
    status = "error" if out is None else ("ok" if len(out.picks) >= 2 else "partial")
    history = [Message("user", case.prompt), Message("assistant", out.model_dump_json() if out else "{}")]
    followup_ok, prev, excluded = None, records[:], set()
    for turn, fu in enumerate(case.followups, start=1):
        first = prev[0] if prev else None
        if fu.feedback == "seen" and first:
            text = f"I've already seen {first.title}. Suggest different movies."
        elif fu.feedback == "reject" and first:
            text = f"Not {first.title}, give me something else."
        else:
            text = fu.text or "Something else, please."
        if fu.feedback in ("seen", "reject") and first and first.movie_id is not None:
            excluded.add(first.movie_id)
        o, t = run_baseline(text, llm, request_id=case.id, history=history)
        traces.append(t)
        before = len(records)
        add(o, turn)
        prev = records[before:]
        history += [Message("user", text), Message("assistant", o.model_dump_json() if o else "{}")]
        ok = bool(prev) and not ({r.movie_id for r in prev} & excluded)
        followup_ok = ok if followup_ok is None else (followup_ok and ok)
    return records, traces, status, [], None, followup_ok


def judge_records(records: list[PickRecord], case: EvalCase, cat: Catalogue, jllm) -> None:
    for r in records:
        row = cat.row(r.movie_id) if r.movie_id is not None else None
        if row is None:
            r.relevance, r.judge_rationale = 1.0, "movie does not exist"
            continue
        try:
            s = judge_pick(case.prompt, row, jllm)
            r.relevance, r.judge_rationale = float(s.score), s.rationale
        except Exception as exc:  # noqa: BLE001
            r.judge_rationale = f"judge failed: {exc}"


def write_summary(summary: pd.DataFrame, path: Path, header: str) -> None:
    cols = list(summary.columns)
    lines = [header, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in summary.iterrows():
        lines.append("| " + " | ".join("–" if pd.isna(v) else str(v) for v in row) + " |")
    path.write_text("\n".join(lines) + "\n")


def run(systems: list[str], ids: list[str] | None, judge: bool, repeats: int) -> Path:
    """Run everything and return the results folder. `repeats` > 1 reruns each
    case to measure variance (temperature is 0, but providers aren't fully
    deterministic)."""
    load_dotenv()
    cases = load_testset()
    if ids:
        cases = [c for c in cases if c.id in set(ids)]
    out_dir = RESULTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    cat = Catalogue.load()
    agent = MovieAgent.from_disk(config=AgentConfig(trace_dir=None))
    agents = {
        "agent": agent,
        "agent_no_verifier": MovieAgent(agent.movies, agent.index, agent.embedder, agent.llm,
                                        AgentConfig(use_verifier=False, trace_dir=None)),
    }
    jllm = judge_client() if judge else None
    meta = json.loads(Path("data/index/meta.json").read_text())
    config = {
        "systems": systems, "n_cases": len(cases), "repeats": repeats, "judge": judge,
        "llm": f"{agent.llm.provider}/{agent.llm.model}",
        "judge_llm": f"{jllm.provider}/{jllm.model}" if jllm else None,
        "data": {k: meta[k] for k in ("movies_sha", "reviews_sha", "n_movies", "built_at")},
        "code": _git_sha(), "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"results -> {out_dir}  ({len(cases)} cases x {systems})")

    all_records: list[PickRecord] = []
    rows: list[dict] = []
    for n, case in enumerate(cases, start=1):
        for system in systems:
            for rep in range(repeats):
                t0 = time.perf_counter()
                if system == "baseline":
                    recs, traces, status, detected, applied, fu = run_baseline_case(agent.llm, case, cat)
                else:
                    recs, traces, status, detected, applied, fu = run_agent_case(agents[system], case, cat)
                if jllm is not None:
                    judge_records(recs, case, cat, jllm)
                row = score_request(case, system, recs, traces, status, detected, applied, fu)
                row["repeat"] = rep
                rows.append(row)
                all_records += recs
                for t in traces:
                    Tracer.append_jsonl(t, out_dir / "traces.jsonl")
                print(f"[{n}/{len(cases)}] {case.id} {system:<18} status={status:<10} "
                      f"picks={row['n_picks']} viol={row['n_violating']} "
                      f"quote_halluc={row['n_quote_halluc']} ({time.perf_counter() - t0:.0f}s)", flush=True)
        # write partial results after every case so a long run can be stopped any time
        pd.DataFrame(rows).to_csv(out_dir / "per_request.csv", index=False)
        records_frame(all_records).to_csv(out_dir / "picks.csv", index=False)

    per_request = pd.DataFrame(rows)
    summary = aggregate(per_request)
    summary.to_csv(out_dir / "summary.csv", index=False)
    write_summary(summary, out_dir / "summary.md",
                  f"# Eval {out_dir.name}: {len(cases)} cases, LLM {config['llm']}, judge {config['judge_llm']}")
    print("\n" + (out_dir / "summary.md").read_text())
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent vs baseline.")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--ids", default=None, help="Comma-separated test ids (default: all).")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-judge relevance (faster).")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(
        systems=args.systems.split(","),
        ids=args.ids.split(",") if args.ids else None,
        judge=not args.no_judge,
        repeats=args.repeats,
    )


if __name__ == "__main__":
    main()
