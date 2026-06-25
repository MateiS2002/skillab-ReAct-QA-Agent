import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from graph_agent.state import SupervisorState
from graph_agent.supervisor import SupervisorAgent
from memory.manager import PersistentSummaryMemory
from rag.pipeline import process_document


SAMPLE_DOCUMENTS_DIR = Path("sample_documents")
MEMORY_SESSION_ID = os.getenv("MEMORY_SESSION_ID", "default")
MEMORY_WINDOW_SIZE = int(os.getenv("MEMORY_WINDOW_SIZE", "6"))
MEMORY_SUMMARIZE_THRESHOLD = int(os.getenv("MEMORY_SUMMARIZE_THRESHOLD", "10"))


def create_initial_supervisor_state(
    query: str,
    previous_messages: list[dict[str, str]] | None = None,
) -> SupervisorState:
    return {
        "query": query,
        "previous_messages": previous_messages or [],
        "intent": "unknown",
        "filters": {},
        "selected_worker": None,
        "selected_workers": [],
        "worker_results": [],
        "messages": [],
        "final_answer": None,
        "error": None,
        "status": "pending",
    }


def print_result(state: SupervisorState) -> None:
    print("\nSupervisor graph result")
    print(f"Status: {state['status']}")
    print(f"Intent: {state['intent']}")
    print(f"Selected worker: {state['selected_worker']}")
    print(f"Selected workers: {state['selected_workers']}")

    if state["filters"]:
        print(f"Filters: {state['filters']}")

    if state["error"]:
        print(f"Error: {state['error']}")

    if state["worker_results"]:
        print("Worker results:")
        for index, result in enumerate(state["worker_results"], start=1):
            print(f"  {index}. {result}")
    else:
        print("Worker results: none")

    if state["messages"]:
        print("Messages:")
        for message in state["messages"]:
            print(f"  - {message.content}")

    if state["final_answer"]:
        print(f"Final answer: {state['final_answer']}")
    else:
        print("Final answer: none")


def main() -> None:
    supervisor = SupervisorAgent()
    graph = supervisor.build_graph()
    memory = PersistentSummaryMemory(
        window_size=MEMORY_WINDOW_SIZE,
        summarize_threshold=MEMORY_SUMMARIZE_THRESHOLD,
    )

    print("LangGraph Supervisor Agent")
    print("Type a query and press Enter.")
    print("Commands: /exit, /quit, /history, /clear, /load <file|path|all>")
    print(f"Memory session: {MEMORY_SESSION_ID}")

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

        if user_input == "/history":
            memory_context = memory.load_context(MEMORY_SESSION_ID)
            prompt_messages = memory_context.to_prompt_messages()

            if not prompt_messages:
                print("No conversation history yet.")
                continue

            for message in prompt_messages:
                print(f"{message['role'].title()}: {message['content']}")
            continue

        if user_input == "/clear":
            memory.clear(MEMORY_SESSION_ID)
            print("Persistent conversation memory cleared.")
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

        memory_context = memory.load_context(MEMORY_SESSION_ID)
        initial_state = create_initial_supervisor_state(
            user_input,
            previous_messages=memory_context.to_prompt_messages(),
        )

        try:
            final_state = graph.invoke(initial_state)
            print_result(final_state)
        except Exception as error:
            print(f"Graph error: {error}")
            continue

        final_answer = final_state.get("final_answer")
        if not final_answer:
            continue

        try:
            memory.save_turn(MEMORY_SESSION_ID, user_input, final_answer)
        except Exception as error:
            print(f"Memory save error: {error}")


if __name__ == "__main__":
    main()
