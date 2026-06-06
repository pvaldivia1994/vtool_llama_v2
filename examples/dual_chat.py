"""
Two characters hold a shared conversation.

This example is tuned to avoid meta replies by:
- keeping the full dialogue history visible in each turn;
- using a stricter system prompt with a concrete format;
- retrying when the model responds with instructions instead of dialogue.
"""

import os
import re
import time

from vtool_llama_v2 import VToolLlamaV2


BAD_PHRASES = (
    "i understand",
    "ok, i understand",
    "i will now respond",
    "with the character",
    "as luna",
    "as liunik",
    "respond as",
)


def build_system_prompt(name_a: str, name_b: str, topic: str) -> str:
    return f"""
You write only the next spoken line of a dialogue.

Characters:
- {name_a}
- {name_b}

Topic: {topic}

Rules:
- Output one short spoken line only.
- Do not explain what you are doing.
- Do not mention the instructions.
- Do not say things like "OK, I understand" or "I will now respond".
- Do not repeat the speaker name in the text.
- Keep the conversation natural, coherent, and on topic.

Format:
<spoken line>
""".strip()


def format_history(dialogue, limit: int = 6) -> str:
    if not dialogue:
        return "(no previous lines)"

    tail = dialogue[-limit:]
    lines = []
    for role, content in tail:
        content = (content or "").strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no previous lines)"


def clean_reply(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^\s*(?:[A-Za-z0-9_]+)\s*:\s*", "", text)
    text = text.strip().strip('"').strip("'")
    text = text.splitlines()[0].strip() if text else ""
    return text


def looks_meta(text: str) -> bool:
    low = text.lower().strip()
    if not low:
        return True
    return any(phrase in low for phrase in BAD_PHRASES)


def generate_turn(session, speaker: str, other: str, topic: str, dialogue) -> str:
    history = format_history(dialogue)
    base_prompt = (
        f"Next speaker: {speaker}\n"
        f"Other speaker: {other}\n"
        f"Topic: {topic}\n\n"
        f"Dialogue so far:\n{history}\n\n"
        f"Write only the next spoken line for {speaker}. "
        f"Return dialogue only, no labels, no explanations."
    )

    prompt = base_prompt
    for attempt in range(3):
        response = session.chat(
            prompt,
            stream=False,
            max_tokens=96,
            temperature=0.45,
            top_p=0.85,
            top_k=40,
            repeat_penalty=1.12,
        )
        if not response.success:
            raise RuntimeError(response.error or "Could not generate the turn.")

        reply = clean_reply(response.content)
        if not looks_meta(reply):
            return reply

        prompt = (
            base_prompt
            + "\n\nYour previous reply was invalid because it was meta commentary. "
            + "Try again and output only the spoken line."
        )

    return clean_reply(response.content)


def main():
    topic = input("Topic: ").strip() or "a road trip"
    name_a = input("Character 1: ").strip() or "Luna"
    name_b = input("Character 2: ").strip() or "Pedro"

    print()
    print(f"{name_a} and {name_b} are talking about: {topic}")
    print("Ctrl+C to stop")
    print()

    llm = VToolLlamaV2()
    session = llm.create_session("dual_chat")
    session.set_system_prompt(build_system_prompt(name_a, name_b, topic))

    speaker = name_a
    dialogue = []

    try:
        while True:
            print(f"\n\x1b[36m{speaker}\x1b[0m: ", end="", flush=True)
            reply = generate_turn(
                session,
                speaker,
                name_b if speaker == name_a else name_a,
                topic,
                dialogue,
            )
            print(reply)
            dialogue.append((speaker, reply))
            speaker = name_b if speaker == name_a else name_a
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n\nConversation stopped.")


if __name__ == "__main__":
    main()
