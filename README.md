# Movie Night Agent

Describe the movie night you want in plain language. The agent returns 2-3
movies that satisfy every hard requirement, and explains each one with a
quote from a real review.

> *"Not fantasy, something exciting, around 2 hours, nothing from the 90s. I'm
> watching with my 12-year-old son. I like Mission: Impossible and John Wick."*
>
> → The agent notes that John Wick is rated R and the youngest viewer is 12. It keeps
> the action style, limits results to PG-13, and recommends 2-3 verified picks.

Most LLM recommenders break hard constraints and invent reviews. This system is an
agent loop where code, not the model, enforces the rules:

- An LLM **extracts** constraints into a fixed JSON schema.
- **Code** detects conflicts, filters the catalogue exactly, and retrieves candidates with local embeddings.
- An LLM **chooses and explains** from that shortlist.
- A **code verifier** rejects any pick that breaks a rule or misquotes a review, then
  retries (re-choose, or relax the weakest constraint and tell the user).
- **Session memory** applies "seen it" / "too violent" feedback on the next run.

## Architecture

```mermaid
flowchart LR
    U(["Prompt"]) --> E["Extract<br/>LLM"]
    E --> C["Conflicts<br/>code"]
    C --> F["Hard filter<br/>code"]
    F --> R["Retrieve<br/>embeddings"]
    R --> CH["Choose + explain<br/>LLM"]
    CH --> V{"Verify<br/>code"}
    V -- pass --> O(["2-3 picks"])
    V -- "fail (≤2 retries)" --> F
    O --> M[("Memory")]
    M -.-> E
```

Details, schemas and trace format: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

```
agent/      the agent: schemas, llm client, extract, conflicts, filter,
            retrieve, choose, verify, relax, memory, trace, orchestrator
  prompts/  prompt templates (versioned with the code)
app/        Streamlit demo
data/       movie snapshot (parquet + embedding index) and the scripts that built it
eval/       test set, runner, baseline, metrics, LLM judge, results/
tests/      offline unit tests (no network, no LLM)
docs/       architecture, work plan, report material
```

## How to run

Everything is free. The LLM runs on your own computer through [Ollama](https://ollama.com),
so there's no key and no cost. One answer takes about 30-90 seconds on a laptop.

Run each command on its own, from the project folder. Don't paste several lines at once.

### 1. First-time setup (once per computer)

Get the code (or download the ZIP from GitHub and unzip it), then go into the folder:

```bash
git clone https://github.com/sincostitan/movie-night-agent.git
```

```bash
cd movie-night-agent
```

Install [Ollama](https://ollama.com), open it, then download the model (about 7.6 GB):

```bash
ollama pull qwen3.5:9b
```

Create a Python environment (Python 3.11 or newer) and install the packages (about 1.5 GB):

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Create your settings file:

```bash
cp .env.example .env
```

That's it. **The movie data is already in the repo** (`data/movies.parquet`,
`data/reviews.parquet`, `data/index/`), so you need no TMDB key. The small
embedding model (about 90 MB) downloads automatically the first time you run the app.

### 2. Rebuilding the movie data (optional, only to refresh it)

Only do this if you want newer movies or reviews. You need a free
[TMDB API key](https://www.themoviedb.org/settings/api) in `.env` after `TMDB_API_KEY=`.
It takes about 10 minutes, and it changes the data everyone's eval results are based on,
so agree on it as a team first.

```bash
python -m data.fetch_tmdb --n 3000
```

```bash
python -m data.build_index
```

### 3. Run the demo (every time)

```bash
source .venv/bin/activate
```

```bash
streamlit run app/streamlit_app.py
```

Open the URL it prints (usually http://localhost:8501; the port changes if 8501 is busy).
Type a request or click an example. Stop the server with Ctrl-C.

To ask one question without the web page:

```bash
python -m agent "a funny movie under 2 hours for me and my 10 year old"
```

### 4. Test and evaluate

Unit tests (offline, about 1 second):

```bash
pytest
```

Quick eval on two requests:

```bash
python -m eval.run_eval --ids s001,s005 --no-judge
```

Full eval (30 requests x 3 systems, takes hours on a laptop):

```bash
python -m eval.run_eval
```

Results go to `eval/results/<timestamp>/`. `summary.md` there is the results table.

## Results

*Placeholder: filled from `eval/results/<run>/summary.md`.*

| system | violation rate ↓ | title halluc. ↓ | quote halluc. ↓ | relevance (1-5) ↑ | LLM calls | tokens | latency p50 |
|---|---|---|---|---|---|---|---|
| baseline (LLM only) | – | – | – | – | – | – | – |
| agent, no verifier | – | – | – | – | – | – | – |
| **agent** | – | – | – | – | – | – | – |

Test set: – cases (– standard, – conflict, – impossible, – vague, – multi-turn). Model: –. Data snapshot: –.

## Team

| member | role | main contributions |
|---|---|---|
| – | Agent engineer | – |
| – | Evaluation lead | – |
| – | Demo + integration | – |

Movie data from [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.
