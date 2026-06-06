from __future__ import annotations

import json
from dataclasses import dataclass, fields as dc_fields
from pathlib import Path
from typing import Optional

from .exceptions import ConfigError


@dataclass
class ConfigSchema:
    debug: bool = True
    models_directory: str = "C:/_IA/_llama_models"
    default_model: str = "Qwen3-8B-Q4_K_M.gguf"
    system_prompt: str = "Eres un asistente útil y natural."
    n_ctx: int = 4096
    n_batch: int = 512
    gpu_layers: int = -1
    threads: int = 8
    flash_attn: bool = True
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    max_tokens: int = 2048
    seed: int = -1
    enable_logging: bool = True
    enable_console_debug: bool = False
    history_limit: int = 40
    context_reserve_tokens: int = 800
    chat_template_file: str = ""
    show_thinking: bool = True
    enable_text_tool_fallback: bool = True


class ConfigManager:
    REQUIRED_KEYS = frozenset({
        "debug", "system_prompt", "n_ctx", "n_batch",
        "gpu_layers", "temperature", "top_p", "top_k",
        "repeat_penalty", "max_tokens",
        "enable_logging", "history_limit",
        "context_reserve_tokens",
    })

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            self._config_path = Path(__file__).parent / "config.json"
        else:
            self._config_path = Path(config_path)

        self._raw: dict = {}
        self._schema: Optional[ConfigSchema] = None

    def load(self) -> ConfigSchema:
        path = self._config_path

        if not path.exists():
            self._schema = ConfigSchema()
            return self._schema

        try:
            with open(path, "r", encoding="utf-8") as f:
                self._raw = json.load(f)
        except json.JSONDecodeError as e:
            raise ConfigError(f"Error de sintaxis en {path}: {e}") from e

        missing = self.REQUIRED_KEYS - self._raw.keys()
        if missing:
            raise ConfigError(
                f"Faltan claves obligatorias en {path}: {', '.join(sorted(missing))}"
            )

        default_instance = ConfigSchema()
        field_values = {}
        for dc_field in dc_fields(default_instance):
            if dc_field.name in self._raw:
                field_values[dc_field.name] = self._raw[dc_field.name]
            else:
                field_values[dc_field.name] = getattr(default_instance, dc_field.name)

        self._schema = ConfigSchema(**field_values)
        return self._schema

    def reload(self) -> ConfigSchema:
        self._schema = None
        return self.load()

    @property
    def config_path(self) -> Path:
        return self._config_path
