# filing-agent

A LangGraph agent that answers questions about U.S. public companies from their SEC filings, with an
evaluation suite that checks every number against the SEC's own XBRL data.

```
$ uv run filing-agent "What was Apple's revenue in fiscal 2025, and how much did it grow?"
Apple's fiscal 2025 revenue was $416.2 billion, up 6.43% from $391.0 billion in fiscal 2024
(10-K, accession 0000320193-26-000026).
[4 steps · tools: find_company → get_financial_metric → get_financial_metric → calculator]
```

## How it works

```
START → agent ──(tool calls?)──► tools ──► agent ──► … ──► END
              └─(no tool calls)──────────────────────────► END
```

- **`graph.py`**: a LangGraph `StateGraph`. The `agent` node asks the model what to do next; the `tools` node runs the
  calls it asked for and appends the results; a conditional edge loops until the model answers. A step budget stops
  runaway loops and forces an answer with what it has.
- **`tools.py`**: five tools: `find_company` (ticker → CIK), `get_financial_metric` (one annual number from XBRL,
  trying the different tags companies use), `list_filings`, `search_filing` (relevant passages from a 10-K) and a safe
  `calculator` (parses arithmetic; never `eval`s code). Tools never raise: errors come back as data so the agent can
  recover.
- **`sec.py`**: SEC EDGAR client with a disk cache, polite rate limiting and retries.
- **Guardrails**: numbers only from tools, math only through the calculator, `search_filing` refuses non-sec.gov URLs
  (so a document can't steer the agent elsewhere), and every number must be cited with its accession number.

## Evaluation

`evals/build_truth.py` builds 25 questions (5 companies × net income, revenue, growth, margin, a quoted risk) whose
answers come straight from XBRL. `evals/run.py` runs the agent on all of them and scores accuracy, citations, tool
calls, tokens and latency; every run is saved so versions can be compared. With `LANGSMITH_TRACING=true`, each run's
full trajectory is in LangSmith.

| Version | Accuracy | Cited | Avg tool calls | Avg tokens | Notes |
|---|---|---|---|---|---|
| v1 | _run evals_ | | | | baseline |

## Run it

```bash
cp .env.example .env        # add a free Groq key (and a LangSmith key for tracing)
uv sync
set -a; . ./.env; set +a
uv run filing-agent "What was NVIDIA's net income in fiscal 2025?"
uv run python evals/run.py  # full eval
uv run pytest               # fast checks, no LLM
```
