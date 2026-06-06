"""
Tests para SQLiteChatStore.
"""

import json

import pytest

from vtool_llama_v2.chat_store import SQLiteChatStore


@pytest.fixture
def store(tmp_path):
    s = SQLiteChatStore(tmp_path / "test.db")
    yield s
    s.close()


def test_initialize_creates_schema(store):
    rows = store.list_sessions()
    assert isinstance(rows, list)


def test_upsert_and_get_session(store):
    store.upsert_session(
        session_id="chat_001",
        character_name="LiuniK",
        title="Primera charla",
        summary="Saludo inicial",
        model_name="Qwen3-8B",
    )
    s = store.get_session("chat_001")
    assert s is not None
    assert s["session_id"] == "chat_001"
    assert s["character_name"] == "LiuniK"
    assert s["title"] == "Primera charla"
    assert s["summary"] == "Saludo inicial"
    assert s["model_name"] == "Qwen3-8B"
    assert s["archived"] == 0


def test_session_exists(store):
    assert not store.session_exists("no_existe")
    store.upsert_session(session_id="existe")
    assert store.session_exists("existe")


def test_save_and_load_messages(store):
    store.upsert_session(session_id="chat_002")
    messages = [
        {"role": "system", "content": "Eres un asistente."},
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola!", "thinking": "saludo"},
    ]
    store.replace_session_messages("chat_002", messages)
    loaded = store.load_session_messages("chat_002")
    assert len(loaded) == 3
    assert loaded[0]["role"] == "system"
    assert loaded[1]["role"] == "user"
    assert loaded[2]["role"] == "assistant"
    assert loaded[2]["thinking"] == "saludo"


def test_save_and_load_with_tool_calls(store):
    store.upsert_session(session_id="tools_test")
    messages = [
        {"role": "system", "content": "Eres un asistente."},
        {"role": "user", "content": "Clima?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}],
        },
        {"role": "tool", "content": "Soleado", "tool_call_id": "call_1"},
    ]
    store.replace_session_messages("tools_test", messages)
    loaded = store.load_session_messages("tools_test")
    assert len(loaded) == 4
    assert loaded[2]["tool_calls"] == messages[2]["tool_calls"]
    assert loaded[3]["role"] == "tool"
    assert loaded[3]["tool_call_id"] == "call_1"


def test_delete_session_cascade(store):
    store.upsert_session(session_id="delete_me")
    store.replace_session_messages("delete_me", [
        {"role": "user", "content": "test"},
    ])
    assert store.delete_session("delete_me") is True
    assert not store.session_exists("delete_me")
    assert store.load_session_messages("delete_me") == []


def test_delete_nonexistent(store):
    assert store.delete_session("no_existe") is False


def test_list_by_character(store):
    store.upsert_session(session_id="s1", character_name="A")
    store.upsert_session(session_id="s2", character_name="B")
    store.upsert_session(session_id="s3", character_name="A")
    assert len(store.list_sessions()) == 3
    assert len(store.list_sessions(character_name="A")) == 2
    assert len(store.list_sessions(character_name="B")) == 1


def test_rename_and_summary(store):
    store.upsert_session(session_id="r", title="Viejo")
    assert store.rename_session("r", "Nuevo") is True
    assert store.get_session("r")["title"] == "Nuevo"
    assert store.update_summary("r", "Resumen actualizado") is True
    assert store.get_session("r")["summary"] == "Resumen actualizado"
    assert store.rename_session("no_existe", "x") is False


def test_empty_session_roundtrip(store):
    store.upsert_session(session_id="empty")
    store.replace_session_messages("empty", [])
    assert store.load_session_messages("empty") == []


def test_upsert_updates_existing(store):
    store.upsert_session(session_id="u", title="Antes", summary="v1")
    store.upsert_session(session_id="u", title="Despues", summary="v2")
    s = store.get_session("u")
    assert s["title"] == "Despues"
    assert s["summary"] == "v2"


def test_integration_session_roundtrip(tmp_path):
    db_path = tmp_path / "chat.db"
    store1 = SQLiteChatStore(db_path)
    store1.upsert_session(session_id="full_roundtrip", character_name="Test", title="Roundtrip")
    messages = [
        {"role": "system", "content": "Sistema"},
        {"role": "user", "content": "Mensaje 1"},
        {"role": "assistant", "content": "Resp 1", "thinking": "pensamiento"},
        {"role": "user", "content": "Mensaje 2"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
    ]
    store1.replace_session_messages("full_roundtrip", messages)
    store1.close()

    store2 = SQLiteChatStore(db_path)
    assert store2.session_exists("full_roundtrip")
    loaded = store2.load_session_messages("full_roundtrip")
    assert len(loaded) == 5
    assert loaded[2]["thinking"] == "pensamiento"
    assert loaded[4]["tool_calls"] == messages[4]["tool_calls"]
    store2.close()


def test_upsert_preserves_metadata_when_none(store):
    store.upsert_session(session_id="keep", title="Original", summary="v1", model_name="M1")
    store.upsert_session(session_id="keep", title=None, summary=None, model_name=None)
    s = store.get_session("keep")
    assert s["title"] == "Original"
    assert s["summary"] == "v1"
    assert s["model_name"] == "M1"


def test_upsert_updates_only_provided_fields(store):
    store.upsert_session(session_id="partial", title="T1", summary="S1")
    store.upsert_session(session_id="partial", summary="S2")
    s = store.get_session("partial")
    assert s["title"] == "T1"
    assert s["summary"] == "S2"


def test_replace_session_messages_requires_existing_session(store):
    import pytest
    with pytest.raises(ValueError, match="no existe"):
        store.replace_session_messages("ghost", [{"role": "user", "content": "x"}])


def test_replace_session_messages_atomic_on_failure(store):
    store.upsert_session(session_id="atomic")
    store.replace_session_messages("atomic", [
        {"role": "user", "content": "antes"},
    ])
    try:
        store.replace_session_messages("atomic", [
            {"role": "user", "content": "nuevo"},
            {"role": "assistant", "tool_calls": object()},
        ])
    except (ValueError, Exception):
        pass
    loaded = store.load_session_messages("atomic")
    assert len(loaded) == 1
    assert loaded[0]["content"] == "antes"
