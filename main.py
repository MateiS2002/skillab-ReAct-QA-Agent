import os
from pathlib import Path
import shutil
import textwrap

from dotenv import load_dotenv

load_dotenv()

from agent import run_agent
from rag.pipeline import process_document


SAMPLE_DOCUMENTS_DIR = Path("sample_documents")


def print_wrapped(label: str, text: str) -> None:
    terminal_width = shutil.get_terminal_size(fallback=(100, 24)).columns
    wrapped_width = max(40, terminal_width - len(label) - 2)
    paragraphs = text.splitlines() or [""]

    for index, paragraph in enumerate(paragraphs):
        prefix = f"{label}: " if index == 0 else " " * (len(label) + 2)

        if not paragraph.strip():
            print(prefix.rstrip())
            continue

        wrapped_lines = textwrap.wrap(
            paragraph,
            width=wrapped_width,
            replace_whitespace=False,
            drop_whitespace=True,
        )

        if not wrapped_lines:
            print(prefix.rstrip())
            continue

        print(prefix + wrapped_lines[0])

        for line in wrapped_lines[1:]:
            print(" " * len(prefix) + line)


def main():
    print("ReAct QA Agent")
    print("Type your question and press Enter.")
    print(
        "Commands: /exit, /quit, /verbose on, /verbose off, /history, /clear, "
        "/load <file|path|all>"
    )
    print(f"Using provider: {os.getenv("LLM_PROVIDER")}")

    verbose = False
    conversation_history = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except EOFError:
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        if user_input in {"/exit", "/quit"}:
            print("Goodbye.")
            break

        if user_input == "/verbose on":
            verbose = True
            print("Verbose tracing enabled.")
            continue

        if user_input == "/verbose off":
            verbose = False
            print("Verbose tracing disabled.")
            continue

        if user_input == "/history":
            if not conversation_history:
                print("No conversation history yet.")
                continue

            for message in conversation_history:
                print_wrapped(message["role"].title(), message["content"])

            continue

        if user_input == "/clear":
            conversation_history.clear()
            print("Conversation history cleared.")
            continue

        if user_input.startswith("/load"):
            target = user_input.removeprefix("/load").strip()
            if not target:
                print("Usage: /load <file|path|all>")
                continue

            if target == "all":
                supported_extensions = ("*.txt", "*.pdf", "*.docx")
                paths = []

                for pattern in supported_extensions:
                    paths.extend(SAMPLE_DOCUMENTS_DIR.glob(pattern))

                paths = sorted(paths)
                if not paths:
                    print(f"No supported documents found in {SAMPLE_DOCUMENTS_DIR}.")
                    continue
            else:
                path = Path(target)
                if not path.exists():
                    path = SAMPLE_DOCUMENTS_DIR / target
                paths = [path]

            for path in paths:
                if not path.exists():
                    print(f"Document not found: {path}")
                    continue

                result = process_document(path)
                if result.success:
                    print(f"Loaded: {path.name}")
                else:
                    print(f"Failed to load {path.name}: {result.error}")
            continue

        try:
            answer = run_agent(
                user_input,
                conversation_history=conversation_history,
                max_iterations=7,
                verbose=verbose,
            )
        except Exception as error:
            print(f"Agent error: {error}")
            continue

        print_wrapped("Agent", answer)
        conversation_history.append({"role": "user", "content": user_input})
        conversation_history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
