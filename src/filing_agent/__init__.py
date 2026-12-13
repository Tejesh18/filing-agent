"""filing-agent: a LangGraph agent that answers questions about U.S. public companies from SEC filings.

    uv run filing-agent "What was Apple's net income in fiscal 2024?"
"""
from __future__ import annotations

import sys


def main() -> None:
    from .graph import ask
    q = " ".join(sys.argv[1:]) or "What was Apple's revenue in fiscal 2024, and how much did it grow from 2023?"
    r = ask(q)
    print(r["answer"])
    print(f"\n[{r['steps']} steps · tools: {' → '.join(r['tool_calls']) or 'none'} · {r['tokens']} tokens]")
