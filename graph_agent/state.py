from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

DataSource = Literal["rag", "csv", "sql"]
ReaderStatus = Literal["pending", "success", "retry", "fallback", "failed"]
Intent = Literal[
    "search",
    "extract",
    "summarize",
    "aggregate",
    "compare",
    "filter",
    "unknown",
]


class DataReaderState(TypedDict):
    query: str
    selected_source: DataSource | None
    generated_query: str | None
    retry_count: int
    max_retries: int
    sources_tried: Annotated[list[str], add]  # reducer
    result: dict[str, Any] | None
    error: str | None
    status: ReaderStatus
    final_answer: str | None


class SupervisorState(TypedDict):
    query: str
    previous_messages: list[dict[str, str]]
    intent: Intent
    filters: dict[str, Any]
    selected_workers: Annotated[list[str], add]  # reducer
    selected_worker: str | None
    worker_results: Annotated[list[dict[str, Any]], add]  # reducer
    messages: Annotated[list[BaseMessage], add_messages]  # reducer
    final_answer: str | None
    error: str | None
    status: str
