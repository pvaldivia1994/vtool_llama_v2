"""
vtool_llama_v2 — Versión simplificada de vtool_llama.

Sin sistema de personajes, soul, psicología ni compilador.
API limpia, sin monkey-patching.

Uso básico:
    from vtool_llama_v2 import VToolLlamaV2

    llm = VToolLlamaV2()
    res = llm.chat("Hola")                               # ChatResponse
    print(res.content)

    for chunk in llm.chat("Explícame Python", stream=True):  # Generator[ChatResponse]
        print(chunk.content, end="")

    res = llm.chat("Hola", return_thinking=True)         # ChatResponse con .thinking
    print(f"[{res.thinking}]\\n{res.content}")
"""

from __future__ import annotations

from .chat_store import SQLiteChatStore
from .client import VToolLlamaV2
from .config import ConfigSchema
from .exceptions import (
    ConfigError,
    EmptyPromptError,
    InferenceError,
    InvalidModelError,
    ModelNotFoundError,
    ModelNotLoadedError,
    OOMError,
    VToolLlamaV2Error,
)
from .memory import ChatResponse, Message
from .session import Session

__version__ = "0.1.0"

__all__ = [
    "SQLiteChatStore",
    "VToolLlamaV2",
    "ConfigSchema",
    "ChatResponse",
    "Message",
    "Session",
    "VToolLlamaV2Error",
    "ModelNotFoundError",
    "InvalidModelError",
    "OOMError",
    "EmptyPromptError",
    "ConfigError",
    "InferenceError",
    "ModelNotLoadedError",
    "__version__",
]
