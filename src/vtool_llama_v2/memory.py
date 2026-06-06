from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from typing import Optional, Any


@dataclass
class ChatResponse:
    content: str = ""
    thinking: str = ""
    tool_calls: Optional[list[dict]] = None
    finish_reason: str = ""
    success: bool = True
    error: str = ""


@dataclass
class Message:
    role: str
    content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None
    tool_call_id: Optional[str] = None
    thinking: str = ""


class ChatMemory:
    def __init__(
        self,
        system_prompt: str = "Eres un asistente útil y natural.",
        history_limit: int = 40,
    ):
        self._system_prompt = system_prompt
        self._history_limit = history_limit
        self._messages: deque[Message] = deque(
            [Message(role="system", content=system_prompt)],
            maxlen=history_limit + 2,
        )

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    @property
    def messages_dict(self) -> list[dict]:
        result = []
        for m in self._messages:
            d = {"role": m.role, "content": m.content}
            if m.tool_calls is not None:
                d["tool_calls"] = m.tool_calls
            if m.tool_call_id is not None:
                d["tool_call_id"] = m.tool_call_id
            if m.thinking:
                d["thinking"] = m.thinking
            result.append(d)
        return result

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str) -> None:
        self._system_prompt = value
        if self._messages and self._messages[0].role == "system":
            self._messages[0].content = value
        else:
            self._messages.appendleft(Message(role="system", content=value))

    def _ensure_system_prompt(self) -> None:
        if not self._messages or self._messages[0].role != "system":
            self._messages.appendleft(Message(role="system", content=self._system_prompt))

    def add_user_message(self, content: str) -> None:
        self._messages.append(Message(role="user", content=content))
        self._ensure_system_prompt()

    def add_assistant_message(
        self,
        content: Optional[str] = None,
        tool_calls: Optional[list[dict]] = None,
        thinking: str = "",
    ) -> None:
        self._messages.append(Message(role="assistant", content=content, tool_calls=tool_calls, thinking=thinking))
        self._ensure_system_prompt()

    def add_tool_message(self, content: str, tool_call_id: str) -> None:
        self._messages.append(Message(role="tool", content=content, tool_call_id=tool_call_id))
        self._ensure_system_prompt()

    def get_context_messages(self) -> list[dict]:
        last_thinking_idx = -1
        for i, m in enumerate(self._messages):
            if m.role == "assistant" and m.thinking:
                last_thinking_idx = i

        result = []
        for i, m in enumerate(self._messages):
            if m.tool_calls is None and (not m.content or not m.content.strip()):
                if not (m.role == "assistant" and m.tool_calls):
                    continue

            d = {"role": m.role, "content": m.content}
            if m.tool_calls is not None:
                d["tool_calls"] = m.tool_calls
            if m.tool_call_id is not None:
                d["tool_call_id"] = m.tool_call_id

            if m.role == "assistant" and m.thinking and i == last_thinking_idx:
                d["content"] = f"<think>\n{m.thinking}\n</think>\n{m.content or ''}"

            result.append(d)
        return result

    def set_history_limit(self, limit: int) -> None:
        self._history_limit = limit
        new_maxlen = limit + 2
        if new_maxlen != self._messages.maxlen:
            items = list(self._messages)
            self._messages = deque(items, maxlen=new_maxlen)

    def clear(self) -> None:
        prompt = self._system_prompt
        if not prompt and self._messages:
            for m in self._messages:
                if m.role == "system" and m.content:
                    prompt = m.content
                    break
        self._messages.clear()
        self._messages.append(Message(role="system", content=prompt or self._system_prompt))

    def _message_to_dict(self, msg: Message) -> dict:
        d: dict = {"role": msg.role, "content": msg.content}
        if msg.tool_calls is not None:
            d["tool_calls"] = msg.tool_calls
        if msg.tool_call_id is not None:
            d["tool_call_id"] = msg.tool_call_id
        if msg.thinking:
            d["thinking"] = msg.thinking
        return d

    @staticmethod
    def _dict_to_message(item: dict) -> Message:
        return Message(
            role=item["role"],
            content=item.get("content"),
            tool_calls=item.get("tool_calls"),
            tool_call_id=item.get("tool_call_id"),
            thinking=item.get("thinking", ""),
        )

    def export_json(self, path: Optional[str] = None) -> str:
        data = [self._message_to_dict(msg) for msg in self._messages]
        json_str = json.dumps(data, ensure_ascii=False, indent=2)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(json_str)
        return json_str

    def import_json(self, json_str_or_path: str) -> None:
        try:
            with open(json_str_or_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, OSError):
            data = json.loads(json_str_or_path)

        if not isinstance(data, list):
            raise ValueError("El JSON debe ser una lista de mensajes")

        for item in data:
            if not isinstance(item, dict) or "role" not in item:
                raise ValueError("Cada mensaje debe tener al menos 'role'")

        self._messages = deque(
            [self._dict_to_message(item) for item in data],
            maxlen=self._messages.maxlen,
        )
        if not self._messages or self._messages[0].role != "system":
            self._messages.appendleft(Message(role="system", content=self._system_prompt))
