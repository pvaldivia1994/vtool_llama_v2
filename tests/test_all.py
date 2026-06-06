"""
Tests de unidad para vtool_llama_v2.

Correr con: pytest (requiere pytest instalado)
O con: python -m pytest tests/

Requiere: pytest
  pip install pytest
"""

from vtool_llama_v2 import VToolLlamaV2, ChatResponse, ConfigSchema, Message, Session
from vtool_llama_v2.exceptions import (
    ConfigError, EmptyPromptError, InferenceError,
    InvalidModelError, ModelNotFoundError, OOMError,
)
import json as _json

from vtool_llama_v2.model import ModelManager


def test_imports():
    assert VToolLlamaV2 is not None
    assert ChatResponse is not None
    assert ConfigSchema is not None
    assert Message is not None
    assert Session is not None


def test_chat_response_defaults():
    cr = ChatResponse()
    assert cr.content == ""
    assert cr.thinking == ""
    assert cr.success is True
    assert cr.error == ""
    assert cr.finish_reason == ""


def test_chat_response_full():
    cr = ChatResponse(content="hola", thinking="razonamiento", finish_reason="stop", success=True)
    assert cr.content == "hola"
    assert cr.thinking == "razonamiento"
    assert cr.success is True
    assert cr.finish_reason == "stop"


def test_chat_response_error():
    cr = ChatResponse(content="", success=False, error="algo salio mal", finish_reason="error")
    assert cr.success is False
    assert cr.error == "algo salio mal"


def test_message():
    m = Message(role="user", content="test")
    assert m.role == "user"
    assert m.content == "test"


def test_config_schema_defaults():
    cfg = ConfigSchema()
    assert cfg.n_ctx == 4096
    assert cfg.temperature == 0.8
    assert cfg.system_prompt == "Eres un asistente útil y natural."


def test_init_without_model():
    llm = VToolLlamaV2(auto_load=False)
    assert llm.model_loading is False
    info = llm.get_model_info()
    assert info["loaded"] is False
    assert info["model_name"] == "No cargado"


def test_empty_prompt():
    llm = VToolLlamaV2(auto_load=False)
    res = llm.chat("")
    assert res.success is False
    assert res.error == "El prompt no puede estar vacío."
    assert res.finish_reason == "error"


def test_chat_without_model():
    llm = VToolLlamaV2(auto_load=False)
    res = llm.chat("hola")
    assert res.success is False
    assert "modelo" in res.error.lower()


def test_stream_without_model():
    llm = VToolLlamaV2(auto_load=False)
    chunks = list(llm.chat("hola", stream=True))
    assert len(chunks) == 1
    assert chunks[0].success is False


def test_thinking_without_model():
    llm = VToolLlamaV2(auto_load=False)
    res = llm.chat("hola", return_thinking=True)
    assert res.success is False


def test_clear_memory():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    s.set_system_prompt("test")
    s._memory.add_user_message("msg")
    assert len(s.get_memory()) == 2
    llm.clear_memory()
    assert len(s.get_memory()) == 1


def test_set_system_prompt():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    s.set_system_prompt("custom prompt")
    assert s.get_memory()[0]["content"] == "custom prompt"


def test_export_import_json():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    s.set_system_prompt("test")
    s._memory.add_user_message("user1")
    s._memory.add_assistant_message("assistant1")
    exported = s.export_memory_json()
    llm2 = VToolLlamaV2(auto_load=False)
    s2 = llm2.active_session
    s2.import_memory_json(exported)
    assert len(s2.get_memory()) == 3


def test_config():
    llm = VToolLlamaV2(auto_load=False)
    cfg = llm.get_config()
    assert isinstance(cfg, ConfigSchema)
    llm.reload_config()


def test_debug_toggle():
    llm = VToolLlamaV2(auto_load=False)
    llm.enable_debug()
    llm.disable_debug()


def test_supports_tools():
    llm = VToolLlamaV2(auto_load=False)
    assert llm.supports_tools() is False


def test_list_models():
    llm = VToolLlamaV2(auto_load=False)
    models = llm.list_available_models()
    assert isinstance(models, list)


def test_repr():
    llm = VToolLlamaV2(auto_load=False)
    r = repr(llm)
    assert "VToolLlamaV2" in r


def test_context_manager():
    with VToolLlamaV2(auto_load=False) as llm:
        assert llm is not None


def test_generate_raw_no_model():
    llm = VToolLlamaV2(auto_load=False)
    try:
        llm.generate_raw([{"role": "user", "content": "hi"}])
    except ModelNotFoundError:
        pass


def test_token_usage():
    llm = VToolLlamaV2(auto_load=False)
    usage = llm.get_token_usage()
    assert "total_tokens" in usage
    assert "max_tokens" in usage
    assert "messages" in usage


# ── Tests de Session ──────────────────────────────────────────

def test_create_session():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("test")
    assert s.session_id == "test"
    assert s.session_id in llm.list_sessions()


def test_session_independence():
    llm = VToolLlamaV2(auto_load=False)
    s1 = llm.create_session("s1")
    s2 = llm.create_session("s2")
    s1._memory.add_user_message("msg from s1")
    s2._memory.add_user_message("msg from s2")
    assert len(s1.get_memory()) == 2
    assert len(s2.get_memory()) == 2
    assert s1.get_memory()[1]["content"] == "msg from s1"
    assert s2.get_memory()[1]["content"] == "msg from s2"


def test_get_session():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("get_test")
    assert llm.get_session("get_test") is s
    assert llm.get_session("no_existe") is None


def test_remove_session():
    llm = VToolLlamaV2(auto_load=False)
    llm.create_session("remove_me")
    assert "remove_me" in llm.list_sessions()
    llm.remove_session("remove_me")
    assert "remove_me" not in llm.list_sessions()


def test_duplicate_session_raises():
    llm = VToolLlamaV2(auto_load=False)
    llm.create_session("dup")
    try:
        llm.create_session("dup")
        assert False, "should have raised"
    except ValueError:
        pass


def test_remove_nonexistent_raises():
    llm = VToolLlamaV2(auto_load=False)
    try:
        llm.remove_session("no_existe")
        assert False, "should have raised"
    except ValueError:
        pass


def test_session_clear_memory():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("clear_test")
    s.set_system_prompt("test")
    s._memory.add_user_message("msg")
    assert len(s.get_memory()) == 2
    s.clear_memory()
    assert len(s.get_memory()) == 1


def test_session_set_system_prompt():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("sp_test")
    s.set_system_prompt("custom")
    assert s.get_memory()[0]["content"] == "custom"


def test_session_export_import():
    llm = VToolLlamaV2(auto_load=False)
    s1 = llm.create_session("e1")
    s1.set_system_prompt("test")
    s1._memory.add_user_message("user")
    e = s1.export_memory_json()
    s2 = llm.create_session("e2")
    s2.import_memory_json(e)
    assert len(s2.get_memory()) == 2


def test_session_chat_no_model():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("chat_test")
    res = s.chat("hola")
    assert res.success is False


def test_session_chat_empty():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("empty_test")
    res = s.chat("")
    assert res.success is False


def test_session_token_usage():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("tu_test")
    u = s.get_token_usage()
    assert "total_tokens" in u


# ── Tests de nuevas funcionalidades ──────────────────────────

def test_set_active_session():
    llm = VToolLlamaV2(auto_load=False)
    s1 = llm.create_session("s1")
    s2 = llm.create_session("s2")
    assert llm.active_session.session_id == "s1"
    llm.set_active_session("s2")
    assert llm.active_session.session_id == "s2"


def test_set_active_session_invalid():
    llm = VToolLlamaV2(auto_load=False)
    try:
        llm.set_active_session("no_existe")
        assert False, "should have raised"
    except ValueError:
        pass


def test_export_import_metadata():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    s.set_system_prompt("test")
    s._memory.add_user_message("user1")
    s._memory.add_assistant_message(
        content="respuesta",
        tool_calls=[{"name": "test_tool", "args": {"x": 1}}],
        thinking="razonamiento profundo",
    )
    s._memory.add_tool_message("tool result", "call_123")
    exported = s.export_memory_json()

    llm2 = VToolLlamaV2(auto_load=False)
    s2 = llm2.active_session
    s2.import_memory_json(exported)
    mem = s2.get_memory()
    assert len(mem) == 4
    assert mem[0]["role"] == "system"
    assert mem[1]["role"] == "user"
    assert mem[2]["role"] == "assistant"
    assert mem[2]["tool_calls"] == [{"name": "test_tool", "args": {"x": 1}}]
    assert mem[3]["role"] == "tool"
    assert mem[3]["tool_call_id"] == "call_123"


def test_export_import_backward_compat():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    old_json = '[\n  {"role": "system", "content": "test"},\n  {"role": "user", "content": "hola"}\n]'
    s.import_memory_json(old_json)
    assert len(s.get_memory()) == 2


def test_import_old_format_no_crash():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    s.import_memory_json('[{"role": "user", "content": "test"}]')
    assert len(s.get_memory()) > 0


def test_enable_text_tool_fallback_cleaning():
    import re
    content = 'Hola <tool_call>{"name":"x","args":{}}</tool_call> mundo'
    cleaned = re.sub(r"<tool_call>\s*\{.*?\}\s*</tool_call>", "", content, flags=re.DOTALL).strip()
    assert cleaned == "Hola  mundo"
    assert "<tool_call>" not in cleaned


def test_reload_config_propagation():
    llm = VToolLlamaV2(auto_load=False)
    s1 = llm.create_session("s1")
    llm.reload_config()
    assert s1._config is llm._config
    assert s1._config.n_ctx == 4096


def test_session_rebind():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("orphan")
    assert s._model_manager is None
    assert hasattr(s, "_bind_model_manager")


# ── Tests de Fase 1: Model Pool ─────────────────────────────

def test_model_pool_reuses_cached():
    llm = VToolLlamaV2(auto_load=False)
    path = llm._resolve_model_path()
    mm = ModelManager(config=llm._config, logger_fn=llm._log_debug, error_fn=llm._log_error)
    mm._model = object()
    mm._model_path = path
    llm._model_pool[path] = mm
    assert path in llm._model_pool
    result = llm._get_or_load_model()
    assert result is mm
    assert result.is_loaded is True


def test_model_pool_reloads_unloaded():
    llm = VToolLlamaV2(auto_load=False)
    path = llm._resolve_model_path()
    mm = ModelManager(config=llm._config, logger_fn=llm._log_debug, error_fn=llm._log_error)
    mm._model = object()
    mm._model_path = path
    llm._model_pool[path] = mm
    assert mm.is_loaded is True
    mm.unload_model()
    assert mm.is_loaded is False
    cached = llm._get_or_load_model()
    assert cached is mm
    assert cached.is_loaded is True


# ── Tests de Fase 1: reload_config ─────────────────────────

def test_reload_config_history_limit():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("cfg_test")
    old_limit = s._memory._history_limit
    llm._config.history_limit = old_limit + 10
    s.reload_from_config()
    assert s._memory._history_limit == old_limit + 10


def test_reload_config_propagates_to_model_manager():
    llm = VToolLlamaV2(auto_load=False)
    mm = ModelManager(config=llm._config, logger_fn=llm._log_debug, error_fn=llm._log_error)
    old_ctx = mm._context_size
    llm._config.n_ctx = old_ctx + 512
    mm.reload_from_config()
    assert mm._context_size == old_ctx + 512


# ── Tests de Fase 2: Session rebind ────────────────────────

def test_create_session_before_load_model_gets_rebound():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.create_session("pre_load")
    assert s._model_manager is None
    mm = ModelManager(config=llm._config, logger_fn=llm._log_debug, error_fn=llm._log_error)
    mm._model = object()
    mm._model_path = "fake"
    llm._default_model_manager = mm
    s._bind_model_manager(mm)
    assert s._model_manager is mm
    assert s._token_counter._tokenize_fn is mm._tokenize_fn


# ── Tests de Fase 2: Export/import ─────────────────────────

def test_export_import_roundtrip_thinking():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    s._memory.add_user_message("user1")
    s._memory.add_assistant_message(content="resp", thinking="mi razonamiento")
    exported = s.export_memory_json()
    data = _json.loads(exported)
    assert any(m.get("thinking") == "mi razonamiento" for m in data)

    llm2 = VToolLlamaV2(auto_load=False)
    s2 = llm2.active_session
    s2.import_memory_json(exported)
    mem = s2.get_memory()
    has_thinking = any(m.get("thinking") == "mi razonamiento" for m in mem)
    assert has_thinking


# ── Tests de Fase 3: Cleanup consistency ───────────────────

def test_validate_response_removes_think():
    s = VToolLlamaV2(auto_load=False).active_session
    assert s._validate_response("hola") == "hola"
    assert s._validate_response("a <think>xxx</think> b") == "a  b"
    assert s._validate_response("x<think>sin cerrar") == "x"


# ── Tests de Fase 3: ChatMemory set_history_limit ──────────

def test_chatmemory_set_history_limit():
    from vtool_llama_v2.memory import ChatMemory
    cm = ChatMemory(history_limit=5)
    assert cm._history_limit == 5
    assert cm._messages.maxlen == 7
    cm.set_history_limit(10)
    assert cm._history_limit == 10
    assert cm._messages.maxlen == 12


# ── Tests de auditoría técnica ──────────────────────────────

def test_chat_fail_does_not_contaminate_memory():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    before = len(s.get_memory())
    res = s.chat("fallo")
    assert res.success is False
    assert len(s.get_memory()) == before


def test_stream_fail_does_not_contaminate_memory():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    before = len(s.get_memory())
    chunks = list(s.chat("fallo", stream=True))
    assert len(chunks) == 1
    assert chunks[0].success is False
    assert len(s.get_memory()) == before


def test_stream_fail_rolls_back_user_message():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    s.set_system_prompt("test")
    s._memory.add_user_message("real msg")
    before = len(s.get_memory())
    mm = ModelManager(config=llm._config, logger_fn=llm._log_debug, error_fn=llm._log_error)
    s._bind_model_manager(mm)
    chunks = list(s.chat("will fail", stream=True))
    assert len(chunks) == 1
    assert chunks[0].success is False
    assert len(s.get_memory()) == before


def test_model_is_loaded_consistency():
    mm = ModelManager(
        config=VToolLlamaV2(auto_load=False)._config,
        logger_fn=lambda tag, msg: None,
        error_fn=lambda msg: None,
    )
    info = mm.get_model_info()
    assert mm.is_loaded is info["loaded"]
    mm._model = object()
    assert mm.is_loaded is True
    assert mm.get_model_info()["loaded"] is True
    mm._model = None
    assert mm.is_loaded is False
    assert mm.get_model_info()["loaded"] is False


def test_config_schema_show_thinking():
    cfg = ConfigSchema()
    assert hasattr(cfg, "show_thinking")
    assert cfg.show_thinking is True


def test_hardware_info_cached():
    mm = ModelManager(
        config=VToolLlamaV2(auto_load=False)._config,
        logger_fn=lambda tag, msg: None,
        error_fn=lambda msg: None,
    )
    hw1 = mm._get_hardware_info()
    hw2 = mm._get_hardware_info()
    assert hw1 is hw2
    mm._hw_cache = None
    hw3 = mm._get_hardware_info()
    assert hw3 is not hw1


# ── Tests de flujo streaming post-verificacion ──────────────

def test_clean_chunk_removes_tool_call():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    chunk = s._clean_chunk("Hola <tool_call>{'name':'x'}</tool_call> mundo")
    assert "<tool_call>" not in chunk
    assert "Hola" in chunk


def test_clean_chunk_preserves_normal_text():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    chunk = s._clean_chunk("Hola mundo")
    assert chunk == "Hola mundo"


def test_validate_response_no_think_leak():
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    assert s._validate_response("a <think>xxx</think> b") == "a  b"
    assert s._validate_response("x<think>sin cerrar") == "x"
    assert s._validate_response("limpio") == "limpio"


def test_clean_content_equivalence():
    """Verify that cleaning chunks + cleaning final = cleaning final only."""
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    chunks = [
        "Hola ",
        "<tool_call>{\"name\":\"test\"}</tool_call>",
        " mundo",
    ]
    final = "".join(chunks)
    cleaned_chunks = "".join(s._clean_chunk(c) for c in chunks)
    cleaned_final = s._clean_content(final)
    assert cleaned_chunks == cleaned_final


def test_stream_yield_text_equivalence():
    """Simulate a stream yield — visible output matches cleaned memory."""
    from vtool_llama_v2.session import _TCLEAN
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    chunks = ["Hola ", "<tool_call>{\"x\":1}</tool_call>", " mundo"]
    visible = ""
    for c in chunks:
        cleaned = _TCLEAN.sub("", c) if s._config.enable_text_tool_fallback else c
        visible += cleaned
    cleaned = s._clean_content("".join(chunks))
    assert visible == cleaned


def test_tool_calls_accumulation_deltas():
    """Simulate multi-tool delta accumulation."""
    llm = VToolLlamaV2(auto_load=False)
    s = llm.active_session
    col_tool_calls: dict[int, dict] = {}

    deltas = [
        [{"index": 0, "id": "call_1", "function": {"name": "get_weather"}}],
        [{"index": 0, "function": {"arguments": '{"city": "'}}],
        [{"index": 0, "function": {"arguments": "Paris"}}],
        [{"index": 0, "function": {"arguments": '"}'}}],
        [{"index": 1, "id": "call_2", "function": {"name": "get_time", "arguments": '{"tz": "UTC"}'}}],
    ]

    for tc_list in deltas:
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

    result = list(col_tool_calls.values())
    assert len(result) == 2
    assert result[0]["id"] == "call_1"
    assert result[0]["function"]["name"] == "get_weather"
    assert result[0]["function"]["arguments"] == '{"city": "Paris"}'
    assert result[1]["id"] == "call_2"
    assert result[1]["function"]["name"] == "get_time"
    assert result[1]["function"]["arguments"] == '{"tz": "UTC"}'


# ── Tests de integracion SQLite ──────────────────────────────

def test_save_to_store_does_not_erase_title_summary_on_repeat():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        llm = VToolLlamaV2(auto_load=False)
        s = llm.create_session("p", chat_db_path=str(db), persistent=True)
        s._memory.add_user_message("hola")
        s.save_to_store(title="Mi Chat", summary="Primer msg")
        first = s._chat_store.get_session("p")
        assert first["title"] == "Mi Chat"
        assert first["summary"] == "Primer msg"
        s._memory.add_user_message("segundo")
        s.save_to_store()
        second = s._chat_store.get_session("p")
        assert second["title"] == "Mi Chat"
        assert second["summary"] == "Primer msg"
        s._chat_store.close()
