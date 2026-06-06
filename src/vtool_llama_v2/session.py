from __future__ import annotations

import json
import re
import time
from typing import Any, Generator, Optional, Union

from .chat_store import SQLiteChatStore
from .config import ConfigSchema
from .memory import ChatMemory, ChatResponse
from .model import ModelManager
from .utils import TokenCounter, is_context_near_limit

_TCLEAN = re.compile(r"<tool_call>\s*\{.*?\}\s*</tool_call>", re.DOTALL)


class Session:
    def __init__(
        self,
        session_id: str,
        model_manager: Optional[ModelManager],
        config: ConfigSchema,
        debug_fn,
        info_fn,
        warning_fn,
        error_fn,
        system_prompt: Optional[str] = None,
        history_limit: Optional[int] = None,
        chat_store: Optional[SQLiteChatStore] = None,
        character_name: Optional[str] = None,
        persistent: bool = False,
    ):
        self._id = session_id
        self._model_manager = model_manager
        self._config = config
        self._log_debug = debug_fn
        self._log_info = info_fn
        self._log_warning = warning_fn
        self._log_error = error_fn

        self._chat_store = chat_store
        self._character_name = character_name
        self._persistent = persistent

        self._memory = ChatMemory(
            system_prompt=system_prompt or config.system_prompt,
            history_limit=history_limit or config.history_limit,
        )

        self._token_counter = TokenCounter()
        if model_manager is not None and model_manager.tokenize_fn:
            self._token_counter.bind(model_manager.tokenize_fn)

        self._generation_start: Optional[float] = None
        self._last_prompt_tokens: int = 0
        self._last_completion_tokens: int = 0
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0

    @property
    def session_id(self) -> str:
        return self._id

    @property
    def memory(self) -> ChatMemory:
        return self._memory

    # ======================================================================
    # Memory API
    # ======================================================================

    def clear_memory(self) -> None:
        self._memory.clear()

    def reset_chat(self) -> None:
        self.clear_memory()

    def get_memory(self) -> list[dict[str, str]]:
        return self._memory.messages_dict

    def set_system_prompt(self, prompt: str) -> None:
        self._memory.system_prompt = prompt

    def export_memory_json(self, path: Optional[str] = None) -> str:
        return self._memory.export_json(path)

    def import_memory_json(self, json_str_or_path: str) -> None:
        self._memory.import_json(json_str_or_path)

    def reload_from_config(self) -> None:
        self._memory.set_history_limit(self._config.history_limit)
        if self._model_manager is not None and self._model_manager.tokenize_fn:
            self._token_counter.bind(self._model_manager.tokenize_fn)

    def _bind_model_manager(self, mm: ModelManager) -> None:
        self._model_manager = mm
        if mm.tokenize_fn:
            self._token_counter.bind(mm.tokenize_fn)

    def set_character_name(self, name: Optional[str]) -> None:
        self._character_name = name

    # ======================================================================
    # Persistence (SQLite)
    # ======================================================================

    def save_to_store(self, summary: Optional[str] = None, title: Optional[str] = None) -> None:
        if self._chat_store is None:
            self._log_warning("No hay chat_store configurado.")
            return
        model_name: Optional[str] = None
        if self._model_manager is not None:
            model_name = self._model_manager.model_name
        self._chat_store.upsert_session(
            session_id=self._id,
            character_name=self._character_name,
            title=title,
            summary=summary,
            model_name=model_name,
        )
        if self._memory.messages_dict:
            self._chat_store.replace_session_messages(self._id, self._memory.messages_dict)

    def load_from_store(self, session_id: str) -> None:
        if self._chat_store is None:
            self._log_warning("No hay chat_store configurado.")
            return
        data = self._chat_store.load_session_messages(session_id)
        if not data:
            self._log_warning(f"No se encontraron mensajes para '{session_id}'.")
            return
        self._id = session_id
        self._memory.import_json(json.dumps(data))

    def delete_from_store(self, session_id: Optional[str] = None) -> bool:
        if self._chat_store is None:
            self._log_warning("No hay chat_store configurado.")
            return False
        sid = session_id or self._id
        return self._chat_store.delete_session(sid)

    def list_saved_sessions(self) -> list[dict]:
        if self._chat_store is None:
            return []
        return self._chat_store.list_sessions(character_name=self._character_name)

    def rename_saved_session(self, title: str) -> bool:
        if self._chat_store is None:
            self._log_warning("No hay chat_store configurado.")
            return False
        return self._chat_store.rename_session(self._id, title)

    # ======================================================================
    # Token Usage
    # ======================================================================

    def get_token_usage(self) -> dict:
        max_tokens = self._config.n_ctx
        reserved = self._config.context_reserve_tokens

        system_text = ""
        history_text = ""
        system_messages = []
        history_messages = []

        for m in self._memory.messages:
            if m.role == "system" and m.content:
                system_text += " " + m.content
                system_messages.append({"role": m.role, "content": m.content})
            elif m.content:
                history_text += " " + m.content
                history_messages.append({"role": m.role, "content": m.content})

        all_msgs = system_messages + history_messages
        system_tokens = self._token_counter.count(system_text)
        history_tokens = self._token_counter.count(history_text)
        total_tokens = self._token_counter.count_messages(all_msgs) if all_msgs else 0
        effective_limit = max(0, max_tokens - reserved)
        prompt_budget = max(0, effective_limit - total_tokens)
        response_capacity = max(0, max_tokens - total_tokens)
        safe_max = min(self._config.max_tokens, response_capacity) if self._config.max_tokens else response_capacity
        usage_pct = round((total_tokens / max_tokens) * 100, 1) if max_tokens > 0 else 0

        return {
            "system_tokens": system_tokens,
            "history_tokens": history_tokens,
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
            "max_tokens": max_tokens,
            "reserved": reserved,
            "effective_context_limit": effective_limit,
            "prompt_budget_available": prompt_budget,
            "response_capacity": response_capacity,
            "safe_max_response_tokens": safe_max,
            "usage_pct": usage_pct,
            "messages": len(self._memory.messages),
        }

    # ======================================================================
    # Tool API
    # ======================================================================

    def add_tool_message(self, content: str, tool_call_id: str) -> None:
        self._memory.add_tool_message(content, tool_call_id)

    # ======================================================================
    # Content cleaning (shared between sync and stream)
    # ======================================================================

    def _clean_chunk(self, text: str) -> str:
        """Remove <tool_call> blocks from a single streaming chunk."""
        if not text or not self._config.enable_text_tool_fallback:
            return text
        return _TCLEAN.sub("", text)

    def _clean_content(self, content: str) -> str:
        """Remove tool_call blocks and residual <think> from content."""
        if not content:
            return content
        if self._config.enable_text_tool_fallback:
            content = _TCLEAN.sub("", content).strip()
        content = self._validate_response(content)
        return content

    def _rollback_last_user_message(self) -> None:
        for i in range(len(self._memory._messages) - 1, -1, -1):
            if self._memory._messages[i].role == "user":
                del self._memory._messages[i]
                break

    @staticmethod
    def _error_stream_generator(error_msg: str) -> Generator[ChatResponse, None, None]:
        yield ChatResponse(content="", success=False, error=error_msg, finish_reason="error")

    # ======================================================================
    # Chat API
    # ======================================================================

    def chat(
        self,
        prompt: str,
        stream: bool = False,
        return_thinking: Optional[bool] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
        tools: Optional[list[dict]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Union[ChatResponse, Generator[ChatResponse, None, None]]:
        if not prompt or not prompt.strip():
            return ChatResponse(content="", success=False, error="El prompt no puede estar vacío.", finish_reason="error")

        if return_thinking is None:
            return_thinking = self._config.show_thinking

        # Validate model BEFORE mutating memory
        if self._model_manager is None:
            if stream:
                return self._error_stream_generator("No hay modelo cargado en esta sesión.")
            return ChatResponse(content="", success=False, error="No hay modelo cargado en esta sesión.", finish_reason="error")

        self._memory.add_user_message(prompt)
        self._auto_trim_if_needed()
        messages = self._memory.get_context_messages()
        self._generation_start = time.perf_counter()

        if stream:
            return self._chat_stream(
                messages, max_tokens, temperature,
                top_p, top_k, repeat_penalty, tools, tool_choice,
                return_thinking,
            )
        return self._chat_sync(
            messages, max_tokens, temperature,
            top_p, top_k, repeat_penalty, tools, tool_choice,
            return_thinking,
        )

    # ======================================================================
    # Internal
    # ======================================================================

    def _chat_sync(self, messages, max_tokens, temperature, top_p, top_k, repeat_penalty, tools, tool_choice, return_thinking) -> ChatResponse:
        try:
            result = self._model_manager.generate(
                messages=messages, stream=False,
                max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repeat_penalty=repeat_penalty,
                tools=tools, tool_choice=tool_choice,
            )

            choice = result["choices"][0]
            msg = choice["message"]
            finish = choice.get("finish_reason", "")
            response_text = msg.get("content") or ""
            tool_calls = msg.get("tool_calls")

            thinking = msg.get("reasoning_content") or ""
            content = response_text

            m = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
            if m:
                if m.group(1).strip():
                    thinking = m.group(1).strip()
                content = content.replace(m.group(0), "", 1).strip()
            u = re.search(r"<think>", content)
            if u:
                content = content[:u.start()].strip()

            content = self._clean_content(content)

            self._record_stats(result)
            self._log_generation_stats()
            self._memory.add_assistant_message(
                content=content,
                tool_calls=tool_calls,
                thinking=thinking,
            )

            if not return_thinking:
                thinking = ""

            return ChatResponse(content=content, thinking=thinking, tool_calls=tool_calls, finish_reason=finish)

        except Exception as e:
            self._rollback_last_user_message()
            return ChatResponse(content="", success=False, error=str(e), finish_reason="error")

    def _chat_stream(self, messages, max_tokens, temperature, top_p, top_k, repeat_penalty, tools, tool_choice, return_thinking) -> Generator[ChatResponse, None, None]:
        try:
            stream = self._model_manager.generate(
                messages=messages, stream=True,
                max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repeat_penalty=repeat_penalty,
                tools=tools, tool_choice=tool_choice,
            )

            full = ""
            mode = "content"
            buf = ""
            col_thinking = ""
            col_content = ""
            col_tool_calls: dict[int, dict] = {}

            for chunk in stream:
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                delta_content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""

                if not delta_content:
                    delta_content = choices[0].get("text", "") or ""

                # Accumulate tool_calls from stream deltas
                tc_list = delta.get("tool_calls")
                if tc_list:
                    for tc in tc_list:
                        idx = tc.get("index", 0)
                        if idx not in col_tool_calls:
                            col_tool_calls[idx] = {
                                "id": tc.get("id", ""),
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        acc = col_tool_calls[idx]
                        if tc.get("id"):
                            acc["id"] = tc["id"]
                        fn = tc.get("function", {})
                        if fn:
                            if fn.get("name"):
                                acc["function"]["name"] = fn["name"]
                            if fn.get("arguments"):
                                acc["function"]["arguments"] += fn["arguments"]

                if reasoning:
                    full += reasoning
                    if return_thinking:
                        yield ChatResponse(thinking=reasoning)
                    continue

                if not delta_content:
                    continue

                full += delta_content
                buf += delta_content

                while True:
                    if mode == "content":
                        idx = buf.find("<think>")
                        if idx == -1:
                            oc = buf.rfind("<")
                            if oc != -1 and "<think>".startswith(buf[oc:]):
                                if buf[:oc]:
                                    chunk = self._clean_chunk(buf[:oc])
                                    col_content += chunk
                                    if chunk:
                                        yield ChatResponse(content=chunk)
                                buf = buf[oc:]
                            else:
                                chunk = self._clean_chunk(buf)
                                col_content += chunk
                                if chunk:
                                    yield ChatResponse(content=chunk)
                                buf = ""
                            break
                        if buf[:idx]:
                            chunk = self._clean_chunk(buf[:idx])
                            col_content += chunk
                            if chunk:
                                yield ChatResponse(content=chunk)
                        buf = buf[idx + 7:]
                        mode = "thinking"
                    else:
                        idx = buf.find("</think>")
                        if idx == -1:
                            cc = buf.rfind("<")
                            if cc != -1 and "</think>".startswith(buf[cc:]):
                                if buf[:cc]:
                                    col_thinking += buf[:cc]
                                    if return_thinking:
                                        yield ChatResponse(thinking=buf[:cc])
                                buf = buf[cc:]
                            else:
                                col_thinking += buf
                                if return_thinking:
                                    yield ChatResponse(thinking=buf)
                                buf = ""
                            break
                        if buf[:idx]:
                            col_thinking += buf[:idx]
                            if return_thinking:
                                yield ChatResponse(thinking=buf[:idx])
                        buf = buf[idx + 8:]
                        mode = "content"

            if buf:
                if mode == "thinking":
                    col_thinking += buf
                    if return_thinking:
                        yield ChatResponse(thinking=buf)
                else:
                    chunk = self._clean_chunk(buf)
                    col_content += chunk
                    if chunk:
                        yield ChatResponse(content=chunk)

            thinking = col_thinking.strip() or ""
            content = col_content or ""
            content = self._clean_content(content)
            tool_calls = list(col_tool_calls.values()) if col_tool_calls else None

            self._memory.add_assistant_message(
                content=content, tool_calls=tool_calls, thinking=thinking,
            )
            self._record_stats_from_stream(stream, full)
            self._log_generation_stats()

        except Exception as e:
            self._rollback_last_user_message()
            yield ChatResponse(content="", success=False, error=str(e), finish_reason="error")

    def _auto_trim_if_needed(self) -> None:
        if self._model_manager is None or not self._model_manager.is_loaded:
            return

        def count_current() -> int:
            msgs = self._memory.get_context_messages()
            return self._token_counter.count_messages(msgs)

        if not is_context_near_limit(
            current_tokens=count_current(),
            max_tokens=self._config.n_ctx,
            reserve_tokens=self._config.context_reserve_tokens,
        ):
            return

        last_user_idx = None
        for i in range(len(self._memory.messages) - 1, -1, -1):
            if self._memory.messages[i].role == "user":
                last_user_idx = i
                break

        digest_candidates = [
            i for i, m in enumerate(self._memory.messages)
            if m.role != "system" and i != last_user_idx
        ]

        for idx in reversed(digest_candidates):
            if not is_context_near_limit(
                current_tokens=count_current(),
                max_tokens=self._config.n_ctx,
                reserve_tokens=self._config.context_reserve_tokens,
            ):
                break
            removed = list(self._memory.messages)[idx]
            self._memory._messages.remove(removed)
            self._log_debug("MEMORY", f"Auto-trim: eliminado mensaje #{idx} ({removed.role})")

    def _validate_response(self, text: str) -> str:
        if not text:
            return text
        cleaned = text.strip()
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
        unclosed = re.search(r"<think>", cleaned)
        if unclosed:
            cleaned = cleaned[:unclosed.start()]
        return cleaned.strip()

    def _record_stats(self, result: Any) -> None:
        try:
            usage = result.get("usage", {})
            self._last_prompt_tokens = usage.get("prompt_tokens", 0)
            self._last_completion_tokens = usage.get("completion_tokens", 0)
            self._total_prompt_tokens += self._last_prompt_tokens
            self._total_completion_tokens += self._last_completion_tokens
        except Exception:
            pass

    def _record_stats_from_stream(self, stream: Any, full_response: str) -> None:
        try:
            if hasattr(stream, "_last_chunk") and stream._last_chunk:
                usage = stream._last_chunk.get("usage", {})
                self._last_prompt_tokens = usage.get("prompt_tokens", 0)
                self._last_completion_tokens = usage.get("completion_tokens", 0)
            else:
                self._last_completion_tokens = len(full_response) // 4
            self._total_prompt_tokens += self._last_prompt_tokens
            self._total_completion_tokens += self._last_completion_tokens
        except Exception:
            pass

    def _log_generation_stats(self) -> None:
        elapsed = time.perf_counter() - self._generation_start if self._generation_start else 0
        tok_s = round(self._last_completion_tokens / elapsed, 2) if elapsed > 0 and self._last_completion_tokens > 0 else 0
        self._log_debug(
            "CHAT",
            f"Inferencia: {self._last_prompt_tokens} prompt + {self._last_completion_tokens} completion "
            f"| {round(elapsed * 1000, 1)}ms | {tok_s} tok/s",
        )

    def __repr__(self) -> str:
        msgs = len(self._memory.messages)
        return f"Session(id='{self._id}', mensajes={msgs})"
