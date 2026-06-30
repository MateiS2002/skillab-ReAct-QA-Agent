import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from graph_agent.data_reader import DataReaderAgent
from graph_agent.state import DataReaderState, SupervisorState
from graph_agent.supervisor import SupervisorAgent
from memory.manager import PersistentSummaryMemory


MEMORY_WINDOW_SIZE = int(os.getenv("MEMORY_WINDOW_SIZE", "6"))
MEMORY_SUMMARIZE_THRESHOLD = int(os.getenv("MEMORY_SUMMARIZE_THRESHOLD", "10"))


_data_reader_agent: DataReaderAgent | None = None
_data_reader_graph = None
_supervisor_agent: SupervisorAgent | None = None
_supervisor_graph = None
_memory: PersistentSummaryMemory | None = None


def create_initial_data_reader_state(query: str) -> DataReaderState:
    return {
        "query": query,
        "selected_source": None,
        "generated_query": None,
        "retry_count": 0,
        "max_retries": 2,
        "sources_tried": [],
        "result": None,
        "error": None,
        "status": "pending",
        "final_answer": None,
    }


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


def get_data_reader_graph():
    global _data_reader_agent, _data_reader_graph

    if _data_reader_graph is None:
        _data_reader_agent = DataReaderAgent()
        _data_reader_graph = _data_reader_agent.build_graph()

    return _data_reader_graph


def get_supervisor_graph():
    global _supervisor_agent, _supervisor_graph

    if _supervisor_graph is None:
        _supervisor_agent = SupervisorAgent()
        _supervisor_graph = _supervisor_agent.build_graph()

    return _supervisor_graph


def get_memory() -> PersistentSummaryMemory:
    global _memory

    if _memory is None:
        _memory = PersistentSummaryMemory(
            window_size=MEMORY_WINDOW_SIZE,
            summarize_threshold=MEMORY_SUMMARIZE_THRESHOLD,
        )

    return _memory


def run_data_analyst_agent(query: str) -> dict[str, Any]:
    graph = get_data_reader_graph()
    initial_state = create_initial_data_reader_state(query)
    final_state = graph.invoke(initial_state)

    return {
        "status": final_state["status"],
        "answer": final_state["final_answer"],
        "error": final_state["error"],
        "metadata": {
            "selected_source": final_state["selected_source"],
            "sources_tried": final_state["sources_tried"],
            "retry_count": final_state["retry_count"],
            "generated_query": final_state["generated_query"],
            "result": final_state["result"],
        },
    }


def run_orchestrator_agent(query: str, session_id: str = "mcp-default") -> dict[str, Any]:
    graph = get_supervisor_graph()
    memory = get_memory()
    memory_context = memory.load_context(session_id)

    initial_state = create_initial_supervisor_state(
        query,
        previous_messages=memory_context.to_prompt_messages(),
    )
    final_state = graph.invoke(initial_state)
    final_answer = final_state.get("final_answer")

    if final_answer:
        memory.save_turn(session_id, query, final_answer)

    return {
        "status": final_state["status"],
        "answer": final_answer,
        "error": final_state["error"],
        "metadata": {
            "session_id": session_id,
            "intent": final_state["intent"],
            "filters": final_state["filters"],
            "selected_worker": final_state["selected_worker"],
            "selected_workers": final_state["selected_workers"],
            "worker_results": final_state["worker_results"],
            "messages": [message.content for message in final_state["messages"]],
        },
    }
