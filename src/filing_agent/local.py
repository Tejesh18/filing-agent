"""A local chat model with tool calling: Qwen3 running on Apple Silicon through MLX. No API key, no cost.

LangChain talks to it like any chat model: bind_tools() gives the model the tool schemas through Qwen's own chat
template, and the <tool_call>{...}</tool_call> blocks it writes are parsed back into LangChain tool calls.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

MODEL_ID = os.environ.get("LOCAL_MODEL", "mlx-community/Qwen3-8B-4bit")
_LOADED: dict[str, Any] = {}
_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _load():
    if MODEL_ID not in _LOADED:
        from mlx_lm import load
        _LOADED[MODEL_ID] = load(MODEL_ID)
    return _LOADED[MODEL_ID]


def _to_chat(messages: list[BaseMessage]) -> list[dict]:
    out = []
    for m in messages:
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": m.content})
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "content": m.content, "name": m.name or ""})
        elif isinstance(m, AIMessage):
            msg = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                msg["tool_calls"] = [{"type": "function", "function": {"name": tc["name"], "arguments": tc["args"]}}
                                     for tc in m.tool_calls]
            out.append(msg)
    return out


class ChatLocalQwen(BaseChatModel):
    tools: list[dict] = []
    max_tokens: int = 700

    @property
    def _llm_type(self) -> str:
        return "local-qwen-mlx"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self.model_copy(update={"tools": [convert_to_openai_tool(t) for t in tools]})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ANN001
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        model, tok = _load()
        prompt = tok.apply_chat_template(_to_chat(messages), tools=self.tools or None, add_generation_prompt=True,
                                         enable_thinking=False, tokenize=False)
        text = generate(model, tok, prompt=prompt, max_tokens=self.max_tokens, sampler=make_sampler(temp=0.0),
                        verbose=False)
        calls = []
        for raw in _CALL.findall(text):
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                continue
            args = d.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": d.get("name", ""), "args": args, "id": f"call_{uuid.uuid4().hex[:12]}"})
        content = re.sub(r"<think>.*?</think>", "", _CALL.sub("", text), flags=re.S).strip()
        n_in, n_out = len(tok.encode(prompt)), len(tok.encode(text))
        msg = AIMessage(content=content, tool_calls=calls,
                        usage_metadata={"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out})
        return ChatResult(generations=[ChatGeneration(message=msg)])
