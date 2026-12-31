"""The agent as a LangGraph state machine.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                    └─(no tool calls)──> END

- `agent` asks the model what to do next given the conversation so far.
- `tools` runs every tool call the model asked for and appends the results.
- A step budget stops runaway loops; the model must then answer with what it has.
"""
from __future__ import annotations

import os
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from . import sec
from .tools import TOOLS

SYSTEM = """You are a financial research analyst answering questions about U.S. public companies from their SEC filings.

Rules:
- Get numbers ONLY from get_financial_metric; never from memory. Use calculator for any arithmetic.
- For qualitative questions, use list_filings then search_filing, and quote the filing's exact words in double
  quotes. Copy quotes character for character from the passages; never paraphrase inside quote marks.
- Answer EVERY part of the question. If the filing does not mention something the question asks about, say so
  plainly (e.g. "The filing does not mention model weights."). Never fill a gap from memory or speculation.
- 8-K items: 1.05 = material cybersecurity incident, 2.02 = earnings, 5.02 = executive changes, 8.01 = other events.
  For a question about ONE named company, always start with find_company, then list_filings (pass item="1.05"
  for a cyber incident), then search_filing on that filing.
- Fiscal years are the company's own (Apple's fiscal 2024 ended September 2024).
- Cite every number with its accession number and the exact source_url the tool returned; cite every quote with the
  exact filing url the tool returned. Never construct or guess a URL.
- Quote money exactly as the tool's "display" field gives it (e.g. "$112.01 billion").
- For margins and growth rates ALWAYS call financial_ratio (kind="margin" or "growth") and report its "percent"
  to 2 decimals. Use calculator only for other arithmetic.
- Never paste raw tool output or JSON into your answer. Write plain sentences.
- If a tool returns an error, try another reasonable approach once; if you still can't tell, say so plainly.
- Answer in 2-6 sentences: the answer first, then the citation."""

MAX_STEPS = int(os.environ.get("FILING_AGENT_MAX_STEPS", "8"))


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # add_messages appends instead of overwriting
    steps: int


def make_model():
    """local (Qwen3-8B on Apple Silicon, no key) unless a provider is chosen: FILING_AGENT_MODEL=groq | anthropic."""
    choice = os.environ.get("FILING_AGENT_MODEL") or ("groq" if os.environ.get("GROQ_API_KEY") else "local")
    if choice == "local":
        from .local import ChatLocalQwen
        return ChatLocalQwen()
    if choice == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"), temperature=0)
    from langchain_groq import ChatGroq
    return ChatGroq(model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0)


def build(model=None):
    llm = (model or make_model()).bind_tools(TOOLS)

    def agent(state: State) -> dict:
        if state.get("steps", 0) >= MAX_STEPS:  # out of budget: answer with what we have, no more tools
            final = llm.invoke([SystemMessage(SYSTEM + "\nYou are out of tool calls. Answer now with what you have."),
                                *state["messages"]])
            return {"messages": [AIMessage(content=final.content)], "steps": state["steps"] + 1}
        reply = llm.invoke([SystemMessage(SYSTEM), *state["messages"]])
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def route(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))  # a crashing tool becomes an error message
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


QUOTE = re.compile(r'["\u201c]([^"\u201c\u201d]{12,}?)["\u201d]')


def _norm(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def check_quotes(answer: str, msgs) -> list[dict]:
    """Every quoted passage in the answer, and whether it appears word for word in a filing the agent read."""
    urls = {tc["args"].get("url") for m in msgs for tc in (getattr(m, "tool_calls", None) or [])
            if tc["name"] == "search_filing"}
    texts = []
    for u in filter(None, urls):
        try:
            texts.append(_norm(sec.filing_text(u)))
        except Exception:  # noqa: BLE001 - an unreadable filing just can't verify anything
            pass
    out = []
    for q in QUOTE.findall(answer):
        parts = [p for p in re.split(r"\s*(?:\.\.\.|\u2026)\s*", _norm(q)) if len(p) >= 4]
        out.append({"quote": q, "verified": bool(parts) and any(all(p in t for p in parts) for t in texts)})
    return out


def ask(question: str, graph=None) -> dict:
    """Run one question. Returns the answer plus the trajectory facts the evals score.
    Quotes are checked against the filings; if one isn't word for word, the agent gets one chance to fix it."""
    graph = graph or build()
    cfg = {"recursion_limit": 2 * MAX_STEPS + 5, "run_name": "filing-agent"}
    out = graph.invoke({"messages": [("user", question)], "steps": 0}, config=cfg)
    quotes = check_quotes(out["messages"][-1].content, out["messages"])
    bad = [q["quote"] for q in quotes if not q["verified"]]
    if bad:
        fix = ("These quotes are not word for word in the filing: " + "; ".join(f'"{b}"' for b in bad) +
               ". Rewrite your answer: copy quotes exactly from the passages (call search_filing again if needed) "
               "or drop the quote marks and paraphrase.")
        out = graph.invoke({"messages": [*out["messages"], ("user", fix)], "steps": out["steps"]}, config=cfg)
        quotes = check_quotes(out["messages"][-1].content, out["messages"])
    msgs = out["messages"]
    calls = [tc["name"] for m in msgs for tc in (getattr(m, "tool_calls", None) or [])]
    usage = [getattr(m, "usage_metadata", None) or {} for m in msgs]
    return {"answer": msgs[-1].content, "tool_calls": calls, "steps": out["steps"], "quotes": quotes,
            "tokens": sum(u.get("total_tokens", 0) for u in usage), "messages": msgs}
