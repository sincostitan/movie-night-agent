# Contributing

## Project rules

1. **Hard constraints are checked in code, always.** Genre, runtime, year and
   rating rules live in `agent/filter.py::violations()`. The filter, the
   verifier and the eval metrics all call that one function. Never re-implement
   a rule somewhere else, and never ask the LLM whether a movie "fits the rules".
2. **No LLM output is trusted unverified.** Every LLM response is parsed into a
   pydantic model from `agent/schemas.py`. Every pick goes through
   `agent/verify.py` before the user sees it. If a check can be done in code, do it in code.
3. **All LLM calls go through `agent/llm.py`.** No other file imports a provider
   SDK. This keeps provider switching to a one-line `.env` change and makes
   token/latency logging automatic.
4. **Everything is traced.** Each step runs inside `tracer.step(...)`. If it
   isn't in the trace, the demo can't show it and the report can't cite it.
5. **No TMDB calls at request time.** The agent reads only `data/`. TMDB is
   called by `data/fetch_tmdb.py`, and by the eval for baseline titles outside
   the catalogue (cached).
6. **Secrets stay in `.env`.** Never commit `.env`, keys, or tokens. Add new
   settings to `.env.example` with a placeholder value.
7. **Tests run offline.** Use the fixtures in `tests/conftest.py` and `FakeLLM`.
   No network and no model downloads in `pytest`.
8. **Prompts are files.** Prompts live in `agent/prompts/` so changes show up in
   diffs and can be cited in the report. When you change a prompt, rerun the eval
   and note the result in the PR.
9. **Schemas change in one place.** Edit `agent/schemas.py` first, then update
   `docs/ARCHITECTURE.md` in the same PR.

## Commands

```bash
streamlit run app/streamlit_app.py                       # demo (http://localhost:8501)
python -m agent "a short comedy for tonight"            # one request on the command line
pytest                                                   # unit tests
python -m eval.run_eval --systems agent --ids s001 --no-judge   # quick eval smoke test
python -m eval.run_eval                                  # full eval (all systems)
python -m data.fetch_tmdb --n 3000 && python -m data.build_index # rebuild data
```

## Workflow

- Branch per task (`agent/verify`, `eval/metrics`, `app/cards`) and merge to `main` through a PR with one reviewer.
- `pytest` must pass before merging. Contract tests marked `xfail(raises=NotImplementedError)`
  turn into real tests as soon as the function is implemented. Remove the marker in the same PR.
- Eval results that go into the report are committed under `eval/results/<run>/`
  (summary files only; large trace files can stay local).
