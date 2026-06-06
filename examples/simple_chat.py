"""
Ejemplo básico de uso de vtool_llama_v2.

Muestra:
  - Inicialización con auto_load
  - Chat síncrono
  - Chat con streaming
  - Chat con thinking (razonamiento)
  - Múltiples sesiones independientes
  - Export/Import de historial
"""

from vtool_llama_v2 import VToolLlamaV2


def ejemplo_basico(llm):
    print("=== Chat síncrono ===")
    res = llm.chat("¿Cuál es la capital de Francia?")
    if res.success:
        print(f"  Respuesta: {res.content}")
        print(f"  Finish reason: {res.finish_reason}")
    else:
        print(f"  Error: {res.error}")
    print()


def ejemplo_streaming(llm):
    print("=== Chat con streaming ===")
    print("  Respuesta: ", end="", flush=True)
    for chunk in llm.chat("Contame tres datos curiosos sobre el agua.", stream=True):
        if chunk.success and chunk.content:
            print(chunk.content, end="", flush=True)
        elif not chunk.success:
            print(f"\n  Error: {chunk.error}", end="", flush=True)
    print("\n")


def ejemplo_thinking(llm):
    print("=== Chat con thinking (razonamiento) ===")
    res = llm.chat("¿Qué es más pesado, un kilo de plumas o un kilo de plomo?",
                   return_thinking=True)
    if res.success:
        if res.thinking:
            print(f"  Razonamiento: {res.thinking}")
        print(f"  Respuesta: {res.content}")
    else:
        print(f"  Error: {res.error}")
    print()


def ejemplo_sesiones(llm):
    print("=== Sesiones independientes ===")
    s1 = llm.create_session("gatos")
    s2 = llm.create_session("perros")

    s1.chat("Hola, quiero hablar de gatos.")
    s2.chat("Hola, prefiero los perros.")

    res1 = s1.chat("¿Qué me decís de los gatos?")
    res2 = s2.chat("¿Contame sobre perros?")

    if res1.success:
        print(f"  Sesión 'gatos': {res1.content[:80]}...")
    if res2.success:
        print(f"  Sesión 'perros': {res2.content[:80]}...")
    print()


def ejemplo_memoria(llm):
    print("=== Export/Import de historial ===")
    s = llm.create_session("memoria_test")
    s.chat("Hola")
    s.chat("¿Cómo estás?")

    exported = s.export_memory_json()
    print(f"  Historial exportado: {len(s.get_memory())} mensajes")

    s2 = llm.create_session("restaurada")
    s2.import_memory_json(exported)
    print(f"  Historial importado: {len(s2.get_memory())} mensajes")
    assert len(s.get_memory()) == len(s2.get_memory())
    print()


def ejemplo_token_usage(llm):
    print("=== Uso de tokens ===")
    llm.chat("Breve mensaje de prueba.")
    usage = llm.get_token_usage()
    print(f"  Mensajes en contexto: {usage['messages']}")
    print(f"  Total tokens: {usage['total_tokens']}")
    print(f"  Límite: {usage['max_tokens']}")
    print(f"  Uso: {usage['usage_pct']}%")
    print()


def ejemplo_info_modelo(llm):
    print("=== Información del modelo ===")
    info = llm.get_model_info()
    print(f"  Modelo: {info['model_name']}")
    print(f"  Cargado: {info['loaded']}")
    print(f"  Contexto: {info['context_size']} tokens")
    print(f"  GPU: {info['gpu_name']}")
    print()


if __name__ == "__main__":
    print("=" * 55)
    print("  vtool_llama_v2 — Ejemplo Simple")
    print("=" * 55)
    print()

    llm = VToolLlamaV2(auto_load=True)

    ejemplo_info_modelo(llm)
    ejemplo_basico(llm)
    ejemplo_streaming(llm)
    ejemplo_thinking(llm)
    ejemplo_sesiones(llm)
    ejemplo_memoria(llm)
    ejemplo_token_usage(llm)

    print("=" * 55)
    print("  Todos los ejemplos completados.")
    print("=" * 55)
