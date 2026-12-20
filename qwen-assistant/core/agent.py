"""Dual-mode multimodal conversation & extensible Agent loop for standalone Qwen Assistant."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from core.attachments import PreparedAttachments
from core.personas import Persona
from core.registry import ToolRegistry

MAX_HISTORY_MESSAGES = 20
MAX_TOOL_OUTPUT_CHARS = 16000

_FENCED_TOOL_RE = re.compile(r"```(?:json|tool)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class AgentStep:
    step: int
    tool: str
    args: dict[str, Any]
    output: str


@dataclass
class AssistantReply:
    reply: str
    steps: list[AgentStep] = field(default_factory=list)
    mode: str = "chat"
    stop_reason: str = "completed"

    def steps_markdown(self) -> str:
        if not self.steps:
            return ""
        lines = []
        for s in self.steps:
            args_str = json.dumps(s.args, ensure_ascii=False)
            preview = s.output if len(s.output) <= 600 else s.output[:600] + "\n…（已截斷）"
            lines.append(f"**步驟 {s.step}：`{s.tool}`**\n- 參數：`{args_str}`\n```text\n{preview}\n```")
        return "\n\n".join(lines)


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Extract a single JSON tool call `{"tool": "...", "args": {...}}` from model output.

    Returns None when the model answered directly with normal prose.
    """
    stripped = (text or "").strip()
    if not stripped:
        return None

    candidates: list[str] = []
    for match in _FENCED_TOOL_RE.finditer(stripped):
        candidates.append(match.group(1).strip())
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and obj["tool"].strip():
            args = obj.get("args")
            if args is None:
                args = {}
            if isinstance(args, dict):
                return obj["tool"].strip(), args
    return None


def _build_agent_system(persona: Persona, tool_docs: str) -> str:
    return (
        f"{persona.system_prompt}\n\n"
        "【Agent 工具使用規則】\n"
        "1. 當使用者需要檢查本機專案程式碼（列目錄、讀檔、搜尋、看 git diff、跑 pytest/ruff）、讀寫工作區筆記、執行 Python 運算、抓取／搜尋網頁或查詢外部橋接服務時，請主動呼叫對應工具取得真實內容，不要猜測未讀過的程式碼。\n"
        "2. 如果問題可以直接憑你的知識、剛附上的圖片或文件內容回答，請**直接用自然語言回答**，不要呼叫任何工具。\n"
        "3. 需要呼叫工具時，請**只輸出一個 JSON 區塊**，格式如下（不要夾雜其他文字）：\n"
        "```json\n"
        '{"tool": "工具名稱", "args": {"參數": "值"}}\n'
        "```\n"
        "4. 收到工具回傳結果後，根據結果整理成清楚的繁體中文答案回覆使用者。\n\n"
        f"【目前可用工具】\n{tool_docs}"
    )


def _trim_history(history: list[dict[str, Any]], max_items: int = MAX_HISTORY_MESSAGES) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for item in history[-max_items:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()})
    return cleaned


def run_turn(
    *,
    user_message: str,
    history: list[dict[str, Any]],
    persona: Persona,
    mode: str,
    ask_fn: Callable[[list[dict[str, Any]]], str],
    registry: ToolRegistry | None = None,
    enabled_plugins: list[str] | set[str] | None = None,
    attachments: PreparedAttachments | None = None,
    max_steps: int = 8,
    stop_event: threading.Event | None = None,
) -> AssistantReply:
    """Execute one user turn in either `chat` (multimodal pure Q&A) or `agent` (tool-enabled) mode."""
    att = attachments or PreparedAttachments()
    doc_ctx = att.document_context()
    user_text = user_message.strip()
    if doc_ctx:
        if user_text:
            composed_user = f"{user_text}\n\n{doc_ctx}"
        else:
            composed_user = f"請閱讀並摘要以下附件內容：\n\n{doc_ctx}"
    else:
        composed_user = user_text or "請描述並分析這張圖片。"

    active_plugins = list(enabled_plugins or [])
    tool_docs = registry.format_docs(active_plugins) if (mode == "agent" and registry is not None) else ""
    use_agent = mode == "agent" and bool(tool_docs)

    system_content = _build_agent_system(persona, tool_docs) if use_agent else persona.system_prompt
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
    messages.extend(_trim_history(history))

    user_msg_obj: dict[str, Any] = {"role": "user", "content": composed_user}
    if att.images_b64:
        user_msg_obj["images"] = list(att.images_b64)
    messages.append(user_msg_obj)

    if not use_agent:
        if stop_event is not None and stop_event.is_set():
            return AssistantReply(reply="⏹ 已取消本次回覆。", mode="chat", stop_reason="stopped")
        answer = ask_fn(messages)
        return AssistantReply(reply=answer or "（模型未回傳內容）", mode="chat", stop_reason="completed")

    steps: list[AgentStep] = []
    for step_idx in range(1, max(1, int(max_steps)) + 1):
        if stop_event is not None and stop_event.is_set():
            return AssistantReply(
                reply="⏹ 已依您的指示停止執行。",
                steps=steps,
                mode="agent",
                stop_reason="stopped",
            )

        raw = ask_fn(messages)
        parsed = parse_tool_call(raw)
        if parsed is None:
            return AssistantReply(reply=raw or "（模型未回傳內容）", steps=steps, mode="agent", stop_reason="completed")

        tool_name, tool_args = parsed
        assert registry is not None
        out = registry.call(tool_name, tool_args, active_plugins)
        if len(out) > MAX_TOOL_OUTPUT_CHARS:
            out = out[:MAX_TOOL_OUTPUT_CHARS] + "\n…（輸出過長已截斷）"

        steps.append(AgentStep(step=step_idx, tool=tool_name, args=tool_args, output=out))
        messages.append({"role": "assistant", "content": raw})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"【工具 `{tool_name}` 回傳結果】\n{out}\n\n"
                    "若資訊已足夠，請直接整理並回覆使用者（不要再輸出工具 JSON）；若仍需進一步操作，可呼叫下一個工具。"
                ),
            }
        )

    # Final synthesis turn if max_steps reached
    messages.append({"role": "user", "content": "已達工具步驟上限，請直接根據目前收集到的資訊回覆使用者最終結論。"})
    final = ask_fn(messages)
    return AssistantReply(
        reply=final or "已達工具步驟上限，請查看上方工具執行紀錄。",
        steps=steps,
        mode="agent",
        stop_reason="max_steps",
    )
