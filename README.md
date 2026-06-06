# vtool_llama_v2

`vtool_llama_v2` es una versión simplificada de `vtool_llama` para trabajar con modelos GGUF mediante `llama-cpp-python`.

El objetivo del proyecto es ofrecer una API limpia para:

- cargar y cambiar modelos locales;
- chatear con o sin streaming;
- manejar varias sesiones independientes;
- persistir historial de chat en SQLite;
- conservar y exportar memoria de conversación;
- consultar uso de tokens y estado del modelo;
- integrar herramientas si el modelo las soporta.

## Requisitos

- Python 3.11 o superior
- Un modelo `.gguf`
- `llama-cpp-python`

El proyecto está pensado principalmente para Windows, aunque puede funcionar en otros entornos compatibles con `llama-cpp-python`.

## Instalación

Instalación local para desarrollo:

```bash
pip install -e .
```

O instalación normal:

```bash
pip install .
```

## Dependencia principal

El paquete usa:

- [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python)

## Configuración

La configuración por defecto vive en [`config.json`](./config.json).

Valores importantes:

- `models_directory`: carpeta donde se buscan los modelos GGUF
- `default_model`: modelo que se carga por defecto
- `system_prompt`: prompt inicial del sistema
- `n_ctx`: tamaño de contexto
- `n_batch`: tamaño de batch
- `gpu_layers`: capas que se intentan mover a GPU
- `threads`: cantidad de hilos
- `temperature`, `top_p`, `top_k`, `repeat_penalty`: parámetros de generación
- `history_limit`: límite de historial por sesión
- `context_reserve_tokens`: reserva para evitar saturar el contexto
- `chat_template_file`: template Jinja2 opcional para chat handlers (ruta relativa al paquete)
- `show_thinking`: mostrar razonamiento por defecto (`true`/`false`)
- `enable_text_tool_fallback`: limpia marcadores de tool calls en salida de texto

Si quieres usar otro archivo de configuración:

```python
from vtool_llama_v2 import VToolLlamaV2

llm = VToolLlamaV2(config_path="ruta/a/tu_config.json")
```

## Uso rápido

```python
from vtool_llama_v2 import VToolLlamaV2

llm = VToolLlamaV2()
res = llm.chat("Hola")

if res.success:
    print(res.content)
else:
    print(res.error)
```

### Streaming

```python
for chunk in llm.chat("Explícame Python", stream=True):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

### Pensamiento / reasoning

```python
res = llm.chat("¿Qué es más pesado, un kilo de plumas o uno de plomo?", return_thinking=True)
print(res.thinking)
print(res.content)
```

## Sesiones

Cada sesión mantiene su propio historial.

```python
from vtool_llama_v2 import VToolLlamaV2

llm = VToolLlamaV2()

s1 = llm.create_session("gatos")
s2 = llm.create_session("perros")

s1.chat("Hablemos de gatos.")
s2.chat("Hablemos de perros.")
```

La sesión activa por defecto se expone con:

```python
llm.active_session
```

Para cambiar la sesión activa:

```python
llm.set_active_session("perros")
```

### Sesiones persistentes (SQLite)

Podés persistir el historial de una sesión a SQLite:

```python
llm = VToolLlamaV2()

s = llm.create_session(
    session_id="chat_001",
    character_name="LiuniK",
    chat_db_path="ruta/a/mis_chats.db",
    persistent=True,
)

s.chat("Hola")
s.save_to_store(title="Mi primer chat", summary="Saludo inicial")

# Recuperar después
s.load_from_store("chat_001")
```

También podés listar, cargar y borrar desde el cliente:

```python
saved = llm.list_saved_chats(character_name="LiuniK", chat_db_path="ruta/a/mis_chats.db")
session = llm.load_saved_chat("chat_001", "ruta/a/mis_chats.db")
llm.delete_saved_chat("chat_001", "ruta/a/mis_chats.db")
```

Las sesiones no persistentes siguen funcionando igual que antes. SQLite es opt-in.

## Memoria

La memoria puede limpiarse, exportarse e importarse. Export/import preserva `thinking`, `tool_calls` y `tool_call_id`.

```python
session = llm.active_session

session.clear_memory()
json_historial = session.export_memory_json()
session.import_memory_json(json_historial)
```

El import es retrocompatible: acepta JSON del formato anterior (solo `role` y `content`).

## Información útil del modelo

```python
info = llm.get_model_info()
print(info["model_name"])
print(info["loaded"])
print(info["context_size"])
```

También puedes consultar:

```python
llm.get_token_usage()
llm.list_available_models()
llm.supports_tools()
```

## Recarga de configuración

Al llamar `reload_config()`, la nueva configuración se propaga a todas las sesiones y modelos existentes:

```python
llm.reload_config()
```

## Carga manual de modelo

Por defecto el cliente intenta cargar el modelo configurado al inicializarse. Si prefieres control manual:

```python
llm = VToolLlamaV2(auto_load=False)
llm.load_model("MiModelo.gguf")
```

También puedes cambiar el modelo en caliente:

```python
llm.switch_model("OtroModelo.gguf")
```

## Herramientas y chat template

El proyecto expone soporte para `tools` cuando el modelo y su chat template lo permiten.

Si usas un template personalizado, configúralo en `chat_template_file` dentro de `config.json`.
La ruta puede ser absoluta o relativa al paquete (ej. `"mi_template.jinja2"` se resuelve contra `src/vtool_llama_v2/`).

## Ejemplos incluidos

En la carpeta [`examples`](./examples) hay cuatro ejemplos:

- `simple_chat.py`: uso básico, streaming, sesiones, memoria y tokens
- `console_chat.py`: chat interactivo desde terminal
- `dual_chat.py`: conversación entre dos personajes
- `character_chat.py`: chat con personaje persistente y SQLite

Ejecuta un ejemplo así:

```bash
python examples/simple_chat.py
```

Para el ejemplo de personajes, elegís uno al iniciar:

```bash
python examples/character_chat.py
```

Personajes incluidos: `luna` (poeta), `liunik` (arquitecto), `zen` (monje).

## API principal

El paquete exporta:

- `VToolLlamaV2` — fachada principal
- `Session` — sesión de chat individual
- `ChatResponse` — respuesta tipada
- `Message` — mensaje individual en memoria
- `ConfigSchema` — esquema de configuración
- `SQLiteChatStore` — almacenamiento persistente en SQLite
- Excepciones del paquete

## Estructura del proyecto

```
src/vtool_llama_v2/
├── __init__.py       # API pública
├── client.py         # Fachada principal y gestión de sesiones
├── model.py          # Carga del modelo e inferencia
├── session.py        # Memoria, chat y métricas por sesión
├── memory.py         # Estructuras de mensajes y respuestas
├── chat_store.py     # Persistencia SQLite
├── config.py         # Esquema y carga de configuración
├── utils.py          # Conteo de tokens y helpers
└── exceptions.py     # Excepciones propias

tests/
├── test_all.py       # Tests de unidad (62)
└── test_chat_store.py # Tests de SQLite (12)
```

## Notas

- El modelo por defecto se busca en `models_directory/default_model`.
- Si no hay modelo cargado, `chat()` devuelve una respuesta fallida en lugar de romper el flujo.
- Un chat fallido no contamina la memoria (se hace rollback del mensaje de usuario).
- La salida streaming y la memoria final siempre muestran el mismo contenido limpio (sin marcadores internos).
- Las tool calls en streaming se reconstruyen correctamente a partir de deltas fragmentados.
- El proyecto usa logging simple por consola cuando `enable_logging` o `enable_console_debug` están activos.
- La suite de tests completa suma **79 tests** y corre sin modelo ni hacks de path.

## Licencia

MIT

