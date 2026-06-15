import json
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from agent import call_llm, llm_client, print_token_usage
from graph_agent.data_reader import DataReaderAgent
from graph_agent.state import DataReaderState, Intent, SupervisorState
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from prompts.registry import PromptRegistry


class SupervisorAgent:
    def __init__(self) -> None:
        self.prompt_registry = PromptRegistry("prompts")
        self.data_reader = DataReaderAgent()
        self.data_reader_graph = self.data_reader.build_graph()

    def build_graph(self):
        graph = StateGraph(SupervisorState)

        graph.add_node("preprocess", self.preprocess)
        graph.add_node("data_reader", self.call_data_reader)
        graph.add_node("postprocess", self.postprocess)

        graph.add_edge(START, "preprocess")
        graph.add_edge("data_reader", "postprocess")
        graph.add_edge("postprocess", END)

        graph.add_conditional_edges(
            "preprocess",
            self.route_after_preprocess,
            {
                "continue": "data_reader",
                "finish": "postprocess",
            },
        )

        return graph.compile()

    def preprocess(self, state: SupervisorState) -> dict[str, Any]:
        query = state["query"].strip()

        if not query:
            return {
                "error": "Query cannot be empty",
                "status": "failed",
            }

        history_context = self._format_previous_messages(state["previous_messages"])
        intent = self._llm_detect_intent(query, history_context) or self._rule_based_detect_intent(query)
        filters = self._llm_extract_filters(query, history_context)

        if intent == "unknown":
            return {
                "query": query,
                "intent": intent,
                "filters": filters,
                "selected_worker": None,
                "status": "success",
                "error": None,
                "final_answer": (
                    "Hello! I am the LangGraph data reader supervisor. "
                    "Ask me a question about documents, CSV data, SQL records, "
                    "or analytics and I will route it to the right worker."
                ),
                "messages": [
                    AIMessage(
                        content="Supervisor handled unknown/non-data intent directly."
                    )
                ],
            }

        return {
            "query": query,
            "intent": intent,
            "filters": filters,
            "selected_worker": "data_reader",
            "selected_workers": ["data_reader"],
            "status": "running",
            "error": None,
            "messages": [
                AIMessage(
                    content=(
                        f"Supervisor selected data_reader for intent={intent} "
                        f"and filters={filters}"
                    )
                )
            ],
        }

    def route_after_preprocess(self, state: SupervisorState) -> str:
        if state["status"] == "failed" or state["final_answer"]:
            return "finish"

        return "continue"

    def call_data_reader(self, state: SupervisorState) -> dict[str, Any]:
        reader_query = self._build_reader_query(state["query"], state["filters"])
        reader_state = self._create_data_reader_state(reader_query)
        result = self.data_reader_graph.invoke(reader_state)

        worker_result = {
            "worker": "data_reader",
            "status": result["status"],
            "source": result["selected_source"],
            "sources_tried": result["sources_tried"],
            "result": result["result"],
            "error": result["error"],
            "final_answer": result["final_answer"],
        }

        status = "worker_completed" if result["result"] else "worker_failed"

        return {
            "worker_results": [worker_result],
            "error": result["error"],
            "status": status,
            "messages": [
                AIMessage(content=f"Data reader finished with status={result['status']}")
            ],
        }

    def postprocess(self, state: SupervisorState) -> dict[str, Any]:
        if state["final_answer"]:
            return {
                "final_answer": state["final_answer"],
                "status": state["status"],
                "messages": [
                    AIMessage(content="Supervisor returned direct final response.")
                ],
            }

        if not state["worker_results"]:
            return {
                "final_answer": state["error"] or "No worker results available.",
                "status": "failed",
            }

        latest_result = state["worker_results"][-1]

        if latest_result.get("error") and not latest_result.get("result"):
            return {
                "final_answer": (
                    "I could not retrieve enough data to answer. "
                    f"Error: {latest_result['error']}"
                ),
                "status": "failed",
            }

        final_answer = self._llm_format_response(state, latest_result)
        if final_answer:
            return {
                "final_answer": final_answer,
                "status": "success",
                "messages": [
                    AIMessage(content="Supervisor generated final response with LLM.")
                ],
            }

        return {
            "final_answer": str(
                latest_result.get("final_answer") or latest_result.get("result")
            ),
            "status": "success",
            "messages": [AIMessage(content="Supervisor returned raw worker result.")],
        }

    @staticmethod
    def _create_data_reader_state(query: str, max_retries: int = 2) -> DataReaderState:
        return {
            "query": query,
            "selected_source": None,
            "generated_query": None,
            "retry_count": 0,
            "max_retries": max_retries,
            "sources_tried": [],
            "result": None,
            "error": None,
            "status": "pending",
            "final_answer": None,
        }

    def _llm_detect_intent(
        self,
        query: str,
        history_context: str,
    ) -> Intent | None:
        prompt = self.prompt_registry.render(
            "intent_detector",
            query=query,
            history=history_context,
        )
        messages = [{"role": "user", "content": prompt}]

        try:
            response = call_llm(messages)
            model = getattr(llm_client, "model", "unknown")
            print(f"LLM intent detector used. model={model}")
            print_token_usage(response.usage, response.elapsed_seconds)

            data = json.loads(response.content)
            intent = data.get("intent")

            if intent in {"search", "aggregate", "compare", "filter", "unknown"}:
                print(f"LLM intent detector selected: {intent}")
                return intent

            print(f"LLM intent detector returned invalid intent: {intent}")
            return None
        except Exception as error:
            print(f"LLM intent detector failed; using rule-based fallback. Error: {error}")
            return None

    def _llm_extract_filters(
        self,
        query: str,
        history_context: str,
    ) -> dict[str, Any]:
        prompt = self.prompt_registry.render(
            "filter_extractor",
            query=query,
            history=history_context,
        )
        messages = [{"role": "user", "content": prompt}]

        try:
            response = call_llm(messages)
            model = getattr(llm_client, "model", "unknown")
            print(f"LLM filter extractor used. model={model}")
            print_token_usage(response.usage, response.elapsed_seconds)

            data = json.loads(response.content)
            filters = data.get("filters", {})

            if isinstance(filters, dict):
                print(f"LLM filter extractor extracted: {filters}")
                return filters

            print(f"LLM filter extractor returned invalid filters: {filters}")
            return {}
        except Exception as error:
            print(f"LLM filter extractor failed; continuing without filters. Error: {error}")
            return {}

    def _llm_format_response(
        self, state: SupervisorState, worker_result: dict[str, Any]
    ) -> str | None:
        prompt = self.prompt_registry.render(
            "supervisor_response",
            query=state["query"],
            intent=state["intent"],
            filters=json.dumps(state["filters"], ensure_ascii=False),
            history=self._format_previous_messages(state["previous_messages"]),
            worker_result=json.dumps(worker_result, ensure_ascii=False),
        )
        messages = [{"role": "user", "content": prompt}]

        try:
            response = call_llm(messages)
            model = getattr(llm_client, "model", "unknown")
            print(f"LLM supervisor response writer used. model={model}")
            print_token_usage(response.usage, response.elapsed_seconds)

            data = json.loads(response.content)
            answer = data.get("answer")

            if isinstance(answer, str) and answer.strip():
                return answer.strip()

            print(f"LLM supervisor response writer returned invalid answer: {answer}")
            return None
        except Exception as error:
            print(f"LLM supervisor response writer failed. Error: {error}")
            return None

    @staticmethod
    def _format_previous_messages(previous_messages: list[dict[str, str]]) -> str:
        if not previous_messages:
            return "No previous messages."

        formatted = []
        for message in previous_messages[-10:]:
            role = message.get("role", "unknown").title()
            content = message.get("content", "")
            formatted.append(f"{role}: {content}")

        return "\n".join(formatted)

    @staticmethod
    def _build_reader_query(query: str, filters: dict[str, Any]) -> str:
        if not filters:
            return query

        return (
            f"{query}\n\n"
            "Resolved context filters from conversation memory: "
            f"{json.dumps(filters, ensure_ascii=False)}"
        )

    @staticmethod
    def _rule_based_detect_intent(query: str) -> Intent:
        normalized = query.lower()

        if any(term in normalized for term in ["sum", "total", "average", "count"]):
            return "aggregate"

        if any(term in normalized for term in ["compare", "difference", "versus", "vs"]):
            return "compare"

        if any(term in normalized for term in ["filter", "where", "only"]):
            return "filter"

        return "search"
