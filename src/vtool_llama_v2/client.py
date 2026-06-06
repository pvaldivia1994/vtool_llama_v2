from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Generator, Optional, Union

from .chat_store import SQLiteChatStore
from .config import ConfigManager, ConfigSchema
from .memory import ChatResponse
from .model import ModelManager
from .session import Session


class VToolLlamaV2:
    def __init__(
        self,
        config_path: Optional[str] = None,
        auto_load: bool = True,
    ):
        self._lock = threading.RLock()

        self._config_manager = ConfigManager(config_path=config_path)
        self._config: ConfigSchema = self._config_manager.load()

        self._debug_enabled = self._config.enable_console_debug

        # Pool de modelos compartidos por ruta absoluta
        self._model_pool: dict[str, ModelManager] = {}

        # Cache de chat stores por db_path
        self._chat_stores: dict[str, SQLiteChatStore] = {}

        self._sessions: dict[str, Session] = {}
        self._default_session: Optional[Session] = None
        self._session_counter = 0
        self._default_model_manager: Optional[ModelManager] = None

        if auto_load:
            try:
                mm = self._get_or_load_model()
                self._default_model_manager = mm
            except Exception as e:
                self._log_warning(f"No se pudo cargar el modelo automáticamente: {e}")

    # ======================================================================
    # Model pool
    # ======================================================================

    def _resolve_model_path(self, model: Optional[str] = None) -> str:
        if model:
            p = Path(model)
            if p.is_absolute():
                return str(p)
            return str(Path(self._config.models_directory) / p)
        return str(Path(self._config.models_directory) / self._config.default_model)

    def _get_or_load_model(self, model: Optional[str] = None) -> ModelManager:
        path = self._resolve_model_path(model)

        if path in self._model_pool:
            mm = self._model_pool[path]
            if not mm.is_loaded:
                self._log_debug("MODEL", f"Recargando modelo desde pool (estaba descargado): {path}")
                mm.load_model(path)
            return mm

        mm = ModelManager(
            config=self._config,
            logger_fn=self._log_debug,
            error_fn=self._log_error,
        )
        mm.load_model(path)
        self._model_pool[path] = mm
        return mm

    def load_model(self, model_path: Optional[str] = None) -> None:
        with self._lock:
            mm = self._get_or_load_model(model_path)
            self._default_model_manager = mm
            for session in self._sessions.values():
                session._bind_model_manager(mm)

    def reload_model(self) -> None:
        with self._lock:
            if self._default_model_manager:
                self._default_model_manager.reload_model()

    def unload_model(self) -> None:
        with self._lock:
            if self._default_model_manager:
                self._default_model_manager.unload_model()

    def switch_model(self, model_path: str) -> None:
        self.load_model(model_path)

    def get_model_info(self) -> dict:
        if self._default_model_manager:
            return self._default_model_manager.get_model_info()
        return ModelManager(self._config, self._log_debug, self._log_error).get_model_info()

    def list_available_models(self) -> list[dict[str, str]]:
        return ModelManager(self._config, self._log_debug, self._log_error).list_available_models()

    def supports_tools(self) -> bool:
        if self._default_model_manager:
            return self._default_model_manager.supports_tools()
        return False

    def generate_raw(self, messages: list[dict], **kwargs) -> Any:
        mm = self._default_model_manager
        if mm is None:
            mm = self._get_or_load_model()
        return mm.generate(messages=messages, **kwargs)

    @property
    def model_loading(self) -> bool:
        if self._default_model_manager:
            return self._default_model_manager.loading
        return False

    # ======================================================================
    # Persistence helpers
    # ======================================================================

    def _get_chat_store(self, chat_db_path: str) -> SQLiteChatStore:
        if chat_db_path not in self._chat_stores:
            self._chat_stores[chat_db_path] = SQLiteChatStore(chat_db_path)
        return self._chat_stores[chat_db_path]

    # ======================================================================
    # Session management
    # ======================================================================

    def create_session(
        self,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        character_name: Optional[str] = None,
        chat_db_path: Optional[str] = None,
        persistent: bool = False,
    ) -> Session:
        with self._lock:
            if session_id is None:
                self._session_counter += 1
                session_id = f"session_{self._session_counter}"

            if session_id in self._sessions:
                raise ValueError(f"Ya existe una sesión con id '{session_id}'")

            if model is not None:
                mm = self._get_or_load_model(model)
            elif self._default_model_manager is not None:
                mm = self._default_model_manager
            else:
                mm = self._default_model_manager

            chat_store: Optional[SQLiteChatStore] = None
            if chat_db_path is not None and persistent:
                chat_store = self._get_chat_store(chat_db_path)

            session = Session(
                session_id=session_id,
                model_manager=mm,
                config=self._config,
                debug_fn=self._log_debug,
                info_fn=self._log_info,
                warning_fn=self._log_warning,
                error_fn=self._log_error,
                chat_store=chat_store,
                character_name=character_name,
                persistent=persistent,
            )
            self._sessions[session_id] = session

            if self._default_session is None:
                self._default_session = session
                if self._default_model_manager is None and model is not None:
                    self._default_model_manager = mm

            return session

    def get_session(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())

    def set_active_session(self, session_id: str) -> None:
        with self._lock:
            if session_id not in self._sessions:
                raise ValueError(f"No existe la sesión '{session_id}'")
            self._default_session = self._sessions[session_id]

    def remove_session(self, session_id: str) -> None:
        with self._lock:
            if session_id not in self._sessions:
                raise ValueError(f"No existe la sesión '{session_id}'")
            if self._default_session is self._sessions[session_id]:
                self._default_session = None
            del self._sessions[session_id]

    @property
    def active_session(self) -> Session:
        with self._lock:
            if self._default_session is None:
                return self.create_session()
            return self._default_session

    # ======================================================================
    # Config API
    # ======================================================================

    def get_config(self) -> ConfigSchema:
        return self._config

    def reload_config(self) -> None:
        with self._lock:
            self._config = self._config_manager.reload()
            for session in self._sessions.values():
                session._config = self._config
                session.reload_from_config()
            for mm in self._model_pool.values():
                mm._config = self._config
                mm.reload_from_config()

    # ======================================================================
    # Debug API
    # ======================================================================

    def enable_debug(self) -> None:
        self._debug_enabled = True
        self._config.enable_console_debug = True

    def disable_debug(self) -> None:
        self._debug_enabled = False
        self._config.enable_console_debug = False

    # ======================================================================
    # Delegation to default session
    # ======================================================================

    def chat(self, prompt: str, **kwargs) -> Union[ChatResponse, Generator[ChatResponse, None, None]]:
        return self.active_session.chat(prompt, **kwargs)

    def clear_memory(self) -> None:
        self.active_session.clear_memory()

    def reset_chat(self) -> None:
        self.active_session.reset_chat()

    def get_memory(self) -> list[dict[str, str]]:
        return self.active_session.get_memory()

    def set_system_prompt(self, prompt: str) -> None:
        self.active_session.set_system_prompt(prompt)

    def export_memory_json(self, path: Optional[str] = None) -> str:
        return self.active_session.export_memory_json(path)

    def import_memory_json(self, json_str_or_path: str) -> None:
        self.active_session.import_memory_json(json_str_or_path)

    def get_token_usage(self) -> dict:
        return self.active_session.get_token_usage()

    def add_tool_message(self, content: str, tool_call_id: str) -> None:
        self.active_session.add_tool_message(content, tool_call_id)

    # ======================================================================
    # Saved chat operations (global helpers)
    # ======================================================================

    def list_saved_chats(
        self,
        character_name: Optional[str] = None,
        chat_db_path: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        if chat_db_path is None:
            return []
        store = self._get_chat_store(chat_db_path)
        return store.list_sessions(character_name=character_name)

    def load_saved_chat(self, session_id: str, chat_db_path: str, force_reload: bool = False) -> Optional[Session]:
        store = self._get_chat_store(chat_db_path)
        if not store.session_exists(session_id):
            self._log_warning(f"No existe la sesión '{session_id}' en {chat_db_path}")
            return None

        meta = store.get_session(session_id)
        char_name = meta.get("character_name") if meta else None

        with self._lock:
            if session_id in self._sessions and not force_reload:
                session = self._sessions[session_id]
                session.load_from_store(session_id)
                if char_name is not None:
                    session.set_character_name(char_name)
                return session
            if session_id in self._sessions and force_reload:
                self.remove_session(session_id)

        session = self.create_session(
            session_id=session_id,
            character_name=char_name,
            chat_db_path=chat_db_path,
            persistent=True,
        )
        session.load_from_store(session_id)
        return session

    def delete_saved_chat(self, session_id: str, chat_db_path: str) -> bool:
        store = self._get_chat_store(chat_db_path)
        return store.delete_session(session_id)

    def rename_saved_chat(self, session_id: str, title: str, chat_db_path: str) -> bool:
        store = self._get_chat_store(chat_db_path)
        return store.rename_session(session_id, title)

    # ======================================================================
    # Context manager
    # ======================================================================

    def __enter__(self) -> "VToolLlamaV2":
        return self

    def __exit__(self, *args: Any) -> None:
        if self._config.enable_logging:
            self._log_info("Sesión finalizada")

    def __repr__(self) -> str:
        nombre = "No cargado"
        loaded = False
        if self._default_model_manager:
            loaded = self._default_model_manager.is_loaded
            nombre = self._default_model_manager.model_name if loaded else "No cargado"
        sesiones = len(self._sessions)
        modelos = len(self._model_pool)
        return f"VToolLlamaV2(modelo='{nombre}', sesiones={sesiones}, modelos_cargados={modelos})"

    # ======================================================================
    # Logging
    # ======================================================================

    def _log_debug(self, tag: str, message: str) -> None:
        if self._debug_enabled:
            print(f"\033[36m[{tag}]\033[0m {message}")

    def _log_info(self, message: str) -> None:
        if self._debug_enabled:
            print(f"\033[32m[INFO]\033[0m {message}")

    def _log_warning(self, message: str) -> None:
        print(f"\033[33m[WARN]\033[0m {message}")

    def _log_error(self, message: str) -> None:
        print(f"\033[31m[ERROR]\033[0m {message}")
