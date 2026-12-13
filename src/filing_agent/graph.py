"""The agent as a LangGraph state machine.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                    └─(no tool calls)──> END

- `agent` asks the model what to do next given the conversation so far.
- `tools` runs every tool call the model asked for and appends the results.
- A step budget stops runaway loops; the model must then answer with what it has.
"""
from __future__ import annotations

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .tools import TOOLS

SYSTEM = """You are a financial research analyst answering questions about U.S. public companies from their SEC filings.

Rules:
- Get numbers ONLY from get_financial_metric; never from memory. Use calculator for any arithmetic.
- For qualitative questions, use list_filings then search_filing and quote the filing.
- Fiscal years are the company's own (Apple's fiscal 2024 ended September 2024).
- Cite every number with its accession number and the exact source_url the tool returned; cite every quote with the
  exact filing url the tool returned. Never construct or guess a URL.
- Quote money exactly as the tool's "display" field gives it (e.g. "$112.01 billion").
- For margins and growth rates ALWAYS call financial_ratio (kind="margin" or "growth") and report its "percent"
  to 2 decimals. Use calculator only for other arithmetic.
- Never paste raw tool output or JSON into your answer. Write plain sentences.
- If a tool returns an error, try another reasonable approach once; if you still can't tell, say so plainly.
- Answer in 2-5 sentences: the answer first, then the citation."""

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


def ask(question: str, graph=None) -> dict:
    """Run one question. Returns the answer plus the trajectory facts the evals score."""
    graph = graph or build()
    out = graph.invoke({"messages": [("user", question)], "steps": 0},
                       config={"recursion_limit": 2 * MAX_STEPS + 5, "run_name": "filing-agent"})
    msgs = out["messages"]
    calls = [tc["name"] for m in msgs for tc in (getattr(m, "tool_calls", None) or [])]
    usage = [getattr(m, "usage_metadata", None) or {} for m in msgs]
    return {"answer": msgs[-1].content, "tool_calls": calls, "steps": out["steps"],
            "tokens": sum(u.get("total_tokens", 0) for u in usage), "messages": msgs}
