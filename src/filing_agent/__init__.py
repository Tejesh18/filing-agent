"""filing-agent: a LangGraph agent that answers questions about U.S. public companies from SEC filings.

    uv run filing-agent "What was Apple's net income in fiscal 2024?"
"""
from __future__ import annotations

import sys


def load_env(path: str = ".env") -> None:
    """Read KEY=value lines from .env into the environment (existing variables win)."""
    import os
    from pathlib import Path
    for p in (Path(path), Path(__file__).resolve().parents[2] / ".env"):
        if p.is_file():
            for line in p.read_text().splitlines():
                k, sep, v = line.strip().partition("=")
                if sep and k and not k.startswith("#"):
                    os.environ.setdefault(k.strip(), v.strip().strip('"'))
            return


def main() -> None:
    load_env()
    from .graph import ask
    q = " ".join(sys.argv[1:]) or "What was Apple's revenue in fiscal 2024, and how much did it grow from 2023?"
    r = ask(q)
    print(r["answer"])
    if r["quotes"]:
        ok = sum(q["verified"] for q in r["quotes"])
        print(f"\n{'✓' if ok == len(r['quotes']) else '✗'} quotes found word for word in the filing: {ok}/{len(r['quotes'])}")
        for q in r["quotes"]:
            if not q["verified"]:
                print(f'  not found: "{q["quote"][:80]}"')
    print(f"\n[{r['steps']} steps · tools: {' → '.join(r['tool_calls']) or 'none'} · {r['tokens']} tokens]")
