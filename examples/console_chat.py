"""
Chat interactivo desde consola con vtool_llama_v2.

Comandos especiales:
  /clear    - Limpia el historial
  /prompt   - Muestra el system prompt actual
  /prompt=  - Cambia el system prompt (ej: /prompt=Eres un poeta)
  /thinking - Alterna mostrar/no mostrar razonamiento
  /sessions - Lista sesiones activas
  /session  - Cambia a otra sesión (ej: /session nombre)
  /new      - Crea una nueva sesión
  /info     - Muestra info del modelo
  /tokens   - Muestra uso de tokens
  /help     - Muestra esta ayuda
  /exit     - Salir
"""

from vtool_llama_v2 import VToolLlamaV2


def mostrar_bienvenida(llm):
    info = llm.get_model_info()
    print()
    print("=" * 60)
    print("  vtool_llama_v2 — Chat de Consola")
    print("=" * 60)
    print(f"  Modelo: {info['model_name']}")
    print(f"  Contexto: {info['context_size']} tokens")
    print(f"  GPU: {info['gpu_name']}")
    print(f"  Sesión activa: {llm.active_session.session_id}")
    print("-" * 60)
    print("  Escribí /help para ver los comandos.")
    print("  Escribí /exit para salir.")
    print("=" * 60)
    print()


def mostrar_ayuda():
    print()
    print("  Comandos:")
    print("    /clear           Limpiar historial")
    print("    /prompt          Mostrar system prompt actual")
    print("    /prompt=<texto>  Cambiar system prompt")
    print("    /thinking        Alternar mostrar razonamiento")
    print("    /sessions        Listar sesiones")
    print("    /session <id>    Cambiar a sesión")
    print("    /new <id>        Crear nueva sesión")
    print("    /info            Información del modelo")
    print("    /tokens          Uso de tokens")
    print("    /help            Mostrar ayuda")
    print("    /exit            Salir")
    print()


def procesar_comando(llm, comando: str) -> bool:
    cmd = comando.strip().lower()

    if cmd == "/exit":
        return False

    if cmd == "/clear":
        llm.active_session.clear_memory()
        print("  Historial limpiado.")

    elif cmd == "/prompt":
        mem = llm.active_session.get_memory()
        if mem:
            print(f"  System prompt: {mem[0]['content']}")

    elif cmd.startswith("/prompt="):
        nuevo = comando[len("/prompt="):].strip()
        if nuevo:
            llm.active_session.set_system_prompt(nuevo)
            print(f"  System prompt actualizado.")
        else:
            print("  Usá: /prompt=Nuevo texto")

    elif cmd == "/thinking":
        llm._config.show_thinking = not llm._config.show_thinking
        print(f"  Mostrar razonamiento: {llm._config.show_thinking}")

    elif cmd == "/sessions":
        sesiones = llm.list_sessions()
        if sesiones:
            print(f"  Sesiones ({len(sesiones)}):")
            for sid in sesiones:
                activa = " (activa)" if sid == llm.active_session.session_id else ""
                print(f"    - {sid}{activa}")
        else:
            print("  No hay sesiones.")

    elif cmd.startswith("/session "):
        sid = comando[len("/session "):].strip()
        if llm.get_session(sid):
            llm.set_active_session(sid)
            print(f"  Cambiado a sesión '{sid}'.")
        else:
            print(f"  No existe la sesión '{sid}'. Creala con /new {sid}")

    elif cmd.startswith("/new "):
        sid = comando[len("/new "):].strip()
        if sid:
            if llm.get_session(sid):
                print(f"  Ya existe la sesión '{sid}'.")
            else:
                llm.create_session(sid)
                print(f"  Sesión '{sid}' creada. Usá /session {sid} para activarla.")
        else:
            print("  Usá: /new nombre_sesion")

    elif cmd == "/info":
        info = llm.get_model_info()
        print(f"  Modelo: {info['model_name']}")
        print(f"  Cargado: {info['loaded']}")
        print(f"  Contexto: {info['context_size']} tokens")
        print(f"  Capas GPU: {info['gpu_layers']}")
        print(f"  GPU: {info['gpu_name']}")

    elif cmd == "/tokens":
        u = llm.get_token_usage()
        print(f"  Mensajes: {u['messages']}")
        print(f"  Tokens: {u['total_tokens']}/{u['max_tokens']} ({u['usage_pct']}%)")
        print(f"  Disponibles: {u['prompt_budget_available']}")

    elif cmd == "/help":
        mostrar_ayuda()

    else:
        print(f"  Comando desconocido: {comando}")
        print("  Escribí /help para ver los comandos.")

    return True


def chat_loop(llm):
    mostrar_bienvenida(llm)

    while True:
        try:
            entrada = input("\n\x1b[32mTú\x1b[0m: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not entrada:
            continue

        if entrada.startswith("/"):
            if not procesar_comando(llm, entrada):
                break
            continue

        mostrar_thinking = llm._config.show_thinking

        print(f"\x1b[36m{llm.active_session.session_id}\x1b[0m: ", end="", flush=True)

        for chunk in llm.chat(entrada, stream=True, return_thinking=mostrar_thinking):
            if not chunk.success:
                print(f"\n\x1b[31mError: {chunk.error}\x1b[0m", end="", flush=True)
                break
            if chunk.thinking:
                print(f"\x1b[33m[{chunk.thinking}]\x1b[0m", end="", flush=True)
            if chunk.content:
                print(chunk.content, end="", flush=True)

        print()


if __name__ == "__main__":
    llm = VToolLlamaV2()
    try:
        chat_loop(llm)
    except KeyboardInterrupt:
        print("\n  Chau!")
    except Exception as e:
        print(f"\n  Error: {e}")
