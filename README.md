# filing-agent

[![tests](https://github.com/Tejesh18/filing-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Tejesh18/filing-agent/actions/workflows/tests.yml)
![accuracy](https://img.shields.io/badge/eval_accuracy-96%25-2ea44f)
![citations](https://img.shields.io/badge/real_citations-80%25-2ea44f)
![runs locally](https://img.shields.io/badge/runs-locally_on_Apple_Silicon-555)
![license](https://img.shields.io/badge/license-MIT-blue)

Ask a question about any U.S. public company and get an answer from its SEC filings, with every number checked
against the SEC's own XBRL data and every quote checked word for word against the filing. It runs **fully local**
on Apple Silicon (Qwen3-8B via MLX, no API key) or on Groq / Claude with one environment variable.

**Live: [8-K Wire](https://tejesh18.github.io/filing-agent/)**: an agent built on this tool watches every Form 8-K
as it lands on EDGAR and writes up the ones that matter (breaches, bankruptcies, CEO and CFO exits, layoffs,
restatements, takeovers) within minutes, every fact quoted from the filing. Plus a
[tracker of every material cyber incident](https://tejesh18.github.io/filing-agent/cyber/) since the SEC rule began.

```
$ uv run filing-agent "What was NVIDIA's net profit margin in fiscal 2025?"
NVIDIA's net profit margin in fiscal 2025 was **55.85%**.

Source: [NVIDIA 10-K filing for fiscal 2025](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/).

[3 steps · tools: find_company → financial_ratio · 3943 tokens]
```

**Results (25 questions, strict scoring, local Qwen3-8B):** accuracy went from **84% → 96%** and real citations
from **20% → 80%** over three versions, each driven by what the evals showed was failing.

## The 8-K wire

Public companies file a Form 8-K within four business days of a major event, and EDGAR's live feed lists each one
with its item numbers. `filing_agent.wire` polls that feed every minute, scores each filing by item (1.05 cyber
incident, 1.03 bankruptcy, 4.02 restatement, 5.02 executive change, 2.05 layoffs, 5.01 change of control...) and by
company size, and reads only the ones worth a reader's time. An executive change counts only when a CEO or CFO is
leaving or being replaced. The model writes a headline, a short summary and two to four facts; each fact's quote is
matched against the filing, and if it's a close paraphrase the filing's own sentence is shown instead. A model claim
with no matching sentence is dropped, and the model is never asked about a filing whose text couldn't be read.

```
uv run python -m filing_agent.wire --once       # one pass over the live feed
uv run python -m filing_agent.wire --backfill   # the last few days
uv run python -m filing_agent.wire --watch --push   # run it live, publishing to the wire-data branch
```

To keep it running on a Mac: `sed "s|__REPO__|$PWD|g" scripts/wire.plist > ~/Library/LaunchAgents/io.github.tejesh18.filing-wire.plist`
then `launchctl load ~/Library/LaunchAgents/io.github.tejesh18.filing-wire.plist`.

## Every material cyber incident on Form 8-K

Since 18 December 2023, a public company must file an 8-K under **Item 1.05** within four business days of deciding
a cyber incident is material. `filing_agent.cyber` finds every such filing with EDGAR full-text search, has the
model read each Item 1.05 section, and keeps a fact only if the model's supporting quote appears **word for word** in
the filing.

**[Browse all 62 filings →](https://tejesh18.github.io/filing-agent/cyber/)** (open any filing to see each fact's quote)

- 35 filings say when the company discovered the incident; the median time from discovery to filing was
  **5 business days**, and 15 filed within four.
- The longest gaps include AT&T (60 business days) and F5 (48); both filings say the Department of Justice
  determined a delay in disclosure was warranted.
- Follow-up 8-Ks ("As previously disclosed...") and filings that give only the date an attack began are labeled
  and kept out of the median.

```
uv run python -m filing_agent.cyber           # rebuild data/cyber_8k.json and docs/cyber/cyber_8k.json
uv run python -m filing_agent.cyber --redate  # recount delays without re-reading
```

## Why I built it

I work at an institutional brokerage, where everything revolves around research on public companies, and a number
is only useful if you can show where it came from. When I pointed an LLM at SEC filings, it answered confidently and
was often wrong: it invented source links and mis-scaled units. So I built an agent that has to get every number from
the SEC's own data and cite the filing, plus an eval suite that checks each answer against XBRL, and let the failures
drive each version.

## How it works

Under the hood it is a LangGraph tool-calling loop with SEC-specific tools:

```mermaid
flowchart LR
    Q([question]) --> A[agent<br/>LLM decides next step]
    A -- tool calls --> T[tools<br/>find_company · get_financial_metric<br/>financial_ratio · list_filings<br/>search_filing · calculator]
    T -- results --> A
    A -- answer + citations --> E([END])
    T <--> S[(SEC EDGAR<br/>XBRL · filings<br/>disk cache)]
```

- **`graph.py`**: a LangGraph `StateGraph`. The `agent` node asks the model what to do next; the `tools` node runs the
  calls it asked for and appends the results; a conditional edge loops until the model answers. A step budget stops
  runaway loops and forces an answer with what it has.
- **`tools.py`**: six tools: `find_company` (ticker → CIK), `get_financial_metric` (one annual number from XBRL,
  trying the different tags companies use, with a ready-formatted value and the real filing link), `financial_ratio`
  (margins and growth computed exactly), `list_filings`, `search_filing` (relevant passages from a 10-K) and a safe
  `calculator` (parses arithmetic; never `eval`s code). Tools never raise: errors come back as data so the agent can
  recover.
- **`sec.py`**: SEC EDGAR client with a disk cache, polite rate limiting and retries.
- **`local.py`**: a LangChain chat model over Qwen3-8B on MLX with native tool calling (Qwen's chat template in,
  `<tool_call>` blocks parsed back into LangChain tool calls), so the whole agent runs offline on a Mac.
- **Guardrails**: numbers only from tools, math only through tools (`financial_ratio`, `calculator`), `search_filing` refuses non-sec.gov URLs
  (so a document can't steer the agent elsewhere), and every number must be cited with its accession number.

## Evaluation

`evals/build_truth.py` builds 25 questions (5 companies × net income, revenue, growth, margin, a quoted risk) whose
answers come straight from XBRL. `evals/run.py` runs the agent on all of them and scores accuracy, citations, tool
calls, tokens and latency; every run is saved so versions can be compared. With `LANGSMITH_TRACING=true`, each run's
full trajectory is in LangSmith.

| Version | What changed | Accuracy | Real citations | Avg tool calls | Avg time |
|---|---|---|---|---|---|
| v1 | Baseline: 5 tools, ReAct-style loop | 84% | 20% | 3.0 | 21.7 s |
| v2 | Tools return real filing links and pre-formatted values; stricter prompt | 76% | 72% | 2.6 | 28.7 s |
| v3 | `financial_ratio` tool computes margins and growth exactly | **96%** | **80%** | **2.4** | 24.7 s |

What the runs taught:
- **v1:** the model invented source URLs (it knew the accession number but guessed the link) and mis-scaled units
  ("$6,197 billion" instead of million). Scoring had been lenient too: raw tool JSON pasted into an answer counted as
  correct, so scoring now ignores pasted JSON and only counts real `sec.gov/Archives` links.
- **v2:** citations and units were fixed, but every margin question failed: the 8B model fetched one number and
  guessed the other.
- **v3:** deterministic work moved into a tool. The model decides *what* to compute; code does the math.

The remaining miss: Salesforce's risk-factor answer linked the right filing but paraphrased the risk instead of quoting it.

## Run it

```bash
uv sync                     # runs locally on Apple Silicon out of the box (downloads Qwen3-8B-4bit once)
cp .env.example .env        # optional: GROQ_API_KEY or FILING_AGENT_MODEL=anthropic, LangSmith tracing
set -a; . ./.env; set +a
uv run filing-agent "What was NVIDIA's net income in fiscal 2025?"
uv run python evals/run.py  # full eval
uv run pytest               # fast checks, no LLM
```
