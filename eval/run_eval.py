"""Run the test set through each system and write metrics.

    python -m eval.run_eval --systems agent,agent_no_verifier,baseline
    python -m eval.run_eval --systems agent --ids s001,s005 --no-judge
    python -m eval.run_eval --resume eval/results/<run>      continue after a rate limit
    python -m eval.run_eval --judge-only eval/results/<run>  (re)run / continue the judge

Free cloud APIs (Gemini) have per-day limits. When one runs out, the run stops,
keeps everything finished so far, and prints the command to continue later.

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

from agent.llm import Message, RateLimitError
from agent.memory import Feedback
from agent.orchestrator import AgentConfig, MovieAgent, new_memory
from agent.trace import Tracer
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


def write_summary(summary: pd.DataFrame, path: Path, header: str) -> None:
    cols = list(summary.columns)
    lines = [header, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in summary.iterrows():
        lines.append("| " + " | ".join("–" if pd.isna(v) else str(v) for v in row) + " |")
    path.write_text("\n".join(lines) + "\n")


def _stop_message(exc: RateLimitError, command: str) -> None:
    print(f"\n*** Stopped: {exc}\n*** Everything finished so far is saved. "
          f"When the limit resets, continue with:\n    {command}\n", flush=True)


def run(systems: list[str], ids: list[str] | None, judge: bool, repeats: int,
        resume: Path | None = None) -> Path:
    """Run everything and return the results folder. `repeats` > 1 reruns each
    case to measure variance (temperature is 0, but providers aren't fully
    deterministic). `resume` continues a stopped run in its own folder,
    skipping every (system, case, repeat) already in per_request.csv."""
    load_dotenv()
    cat = Catalogue.load()
    agent = MovieAgent.from_disk(config=AgentConfig(trace_dir=None, raise_rate_limits=True))
    agents = {
        "agent": agent,
        "agent_no_verifier": MovieAgent(agent.movies, agent.index, agent.embedder, agent.llm,
                                        AgentConfig(use_verifier=False, trace_dir=None,
                                                    raise_rate_limits=True)),
    }
    llm_name = f"{agent.llm.provider}/{agent.llm.model}"

    if resume:
        out_dir = resume
        config = json.loads((out_dir / "config.json").read_text())
        if config["llm"] != llm_name:
            raise SystemExit(f"{out_dir} was run with {config['llm']}, but .env now selects {llm_name}. "
                             "Switch .env back, or start a new run.")
        systems, repeats, judge = config["systems"], config["repeats"], config["judge"]
        ids = config.get("ids")
        config.setdefault("resumed_at", []).append(datetime.now().isoformat(timespec="seconds"))
    else:
        out_dir = RESULTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = json.loads(Path("data/index/meta.json").read_text())
        config = {
            "systems": systems, "ids": ids, "repeats": repeats, "judge": judge,
            "llm": llm_name, "judge_llm": None,
            "data": {k: meta[k] for k in ("movies_sha", "reviews_sha", "n_movies", "built_at")},
            "code": _git_sha(), "started_at": datetime.now().isoformat(timespec="seconds"),
        }
    cases = load_testset()
    if ids:
        cases = [c for c in cases if c.id in set(ids)]
    config["n_cases"] = len(cases)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    rows: list[dict] = []
    old_picks = pd.DataFrame()
    if resume and (out_dir / "per_request.csv").exists():
        rows = pd.read_csv(out_dir / "per_request.csv").to_dict("records")
        if (out_dir / "picks.csv").exists() and (out_dir / "picks.csv").stat().st_size > 1:
            old_picks = pd.read_csv(out_dir / "picks.csv")
    done = {(r["system"], r["id"], int(r["repeat"])) for r in rows}
    todo = len(cases) * len(systems) * repeats - len(done)
    print(f"results -> {out_dir}  ({len(cases)} cases x {systems}; {todo} runs to do, "
          f"{len(done)} already done)  LLM {llm_name}", flush=True)

    all_records: list[PickRecord] = []

    def save() -> None:
        pd.DataFrame(rows).to_csv(out_dir / "per_request.csv", index=False)
        pd.concat([old_picks, records_frame(all_records)], ignore_index=True).to_csv(
            out_dir / "picks.csv", index=False)

    for n, case in enumerate(cases, start=1):
        for system in systems:
            for rep in range(repeats):
                if (system, case.id, rep) in done:
                    continue
                t0 = time.perf_counter()
                try:
                    if system == "baseline":
                        recs, traces, status, detected, applied, fu = run_baseline_case(agent.llm, case, cat)
                    else:
                        recs, traces, status, detected, applied, fu = run_agent_case(agents[system], case, cat)
                except RateLimitError as exc:  # free quota ran out: keep results, stop, resume later
                    save()
                    _stop_message(exc, f"python -m eval.run_eval --resume {out_dir}")
                    return out_dir
                except Exception as exc:  # noqa: BLE001 - one broken case must not kill a long run
                    print(f"  ! {case.id} {system} crashed: {exc!r}", flush=True)
                    recs, traces, status, detected, applied, fu = [], [], "error", [], None, None
                row = score_request(case, system, recs, traces, status, detected, applied, fu)
                row["repeat"] = rep
                rows.append(row)
                all_records += recs
                for t in traces:
                    Tracer.append_jsonl(t, out_dir / "traces.jsonl")
                print(f"[{n}/{len(cases)}] {case.id} {system:<18} status={status:<10} "
                      f"picks={row['n_picks']} viol={row['n_violating']} "
                      f"quote_halluc={row['n_quote_halluc']} ({time.perf_counter() - t0:.0f}s)", flush=True)
        save()  # after every case, so a long run can be stopped any time

    finalize(out_dir)
    if judge:
        judge_results(out_dir, cat=cat)
    return out_dir


def finalize(out_dir: Path) -> pd.DataFrame:
    """(Re)build summary.csv / summary.md from per_request.csv."""
    config = json.loads((out_dir / "config.json").read_text())
    per_request = pd.read_csv(out_dir / "per_request.csv")
    summary = aggregate(per_request)
    summary.to_csv(out_dir / "summary.csv", index=False)
    write_summary(summary, out_dir / "summary.md",
                  f"# Eval {out_dir.name}: {config['n_cases']} cases, LLM {config['llm']}, "
                  f"judge {config.get('judge_llm')}")
    print("\n" + (out_dir / "summary.md").read_text())
    return summary


def judge_results(out_dir: Path, cat: Catalogue | None = None) -> None:
    """Separate pass: score every pick in picks.csv with the judge model, then
    update per_request.csv and the summary. Runs after all systems so the local
    judge model is loaded once instead of swapping models for every case."""
    load_dotenv()
    cat = cat or Catalogue.load()
    cases = {c.id: c for c in load_testset()}
    jllm = judge_client()
    picks = pd.read_csv(out_dir / "picks.csv")
    config = json.loads((out_dir / "config.json").read_text())
    judge_name = f"{jllm.provider}/{jllm.model}"
    if "relevance" not in picks or config.get("judge_llm") not in (None, judge_name):
        picks["relevance"], picks["judge_rationale"] = None, None  # new judge: score everything
    picks["relevance"] = picks["relevance"].astype("float64")
    picks["judge_rationale"] = picks["judge_rationale"].astype("object")
    todo = picks.index[picks["relevance"].isna()]
    print(f"judging {len(todo)} of {len(picks)} picks with {judge_name}", flush=True)
    stopped = None
    for i, idx in enumerate(todo, start=1):
        p = picks.loc[idx]
        row = cat.row(int(p.movie_id)) if pd.notna(p.movie_id) else None
        if row is None:
            picks.loc[idx, ["relevance", "judge_rationale"]] = [1.0, "movie does not exist"]
            continue
        try:
            s = judge_pick(cases[p.request_id].prompt, row, jllm)
            picks.loc[idx, ["relevance", "judge_rationale"]] = [float(s.score), s.rationale]
        except RateLimitError as exc:
            stopped = exc
            break
        except Exception as exc:  # noqa: BLE001 - left unscored; a rerun of --judge-only retries it
            picks.loc[idx, "judge_rationale"] = f"judge failed: {exc}"
        if i % 25 == 0:
            print(f"  judged {i}/{len(todo)}", flush=True)
            picks.to_csv(out_dir / "picks.csv", index=False)
    picks.to_csv(out_dir / "picks.csv", index=False)

    per_request = pd.read_csv(out_dir / "per_request.csv")
    means = picks.groupby(["system", "request_id"])["relevance"].mean()
    per_request["relevance_mean"] = [means.get((r.system, r.id)) for r in per_request.itertuples()]
    per_request.to_csv(out_dir / "per_request.csv", index=False)
    config["judge"], config["judge_llm"] = True, judge_name
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    finalize(out_dir)
    if stopped is not None:
        _stop_message(stopped, f"python -m eval.run_eval --judge-only {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent vs baseline.")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--ids", default=None, help="Comma-separated test ids (default: all).")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-judge relevance (faster).")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--judge-only", metavar="RESULTS_DIR", default=None,
                        help="Only run the LLM judge on an existing results folder "
                             "(continues where it stopped).")
    parser.add_argument("--resume", metavar="RESULTS_DIR", default=None,
                        help="Continue a run that stopped (e.g. at a daily rate limit).")
    parser.add_argument("--max-wait", type=float, default=None, metavar="SECONDS",
                        help="Longest rate-limit pause to sit out before stopping (default 60).")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.max_wait is not None:
        os.environ["LLM_MAX_WAIT_S"] = str(args.max_wait)
    if args.judge_only:
        judge_results(Path(args.judge_only))
        return
    run(
        systems=args.systems.split(","),
        ids=args.ids.split(",") if args.ids else None,
        judge=not args.no_judge,
        repeats=args.repeats,
        resume=Path(args.resume) if args.resume else None,
    )


if __name__ == "__main__":
    main()
