import json
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from agent import call_llm, llm_client, parse_agent_response, print_token_usage
from classifier.intent_classifier import SklearnIntentClassifier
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
        self.intent_classifier = SklearnIntentClassifier(
            allowed_labels={"search", "extract", "summarize", "unknown"}
        )

    def build_graph(self):
        graph = StateGraph(SupervisorState)

        graph.add_node("preprocess", self.preprocess)
        graph.add_node("memory_check", self.memory_check)
        graph.add_node("data_reader", self.call_data_reader)
        graph.add_node("postprocess", self.postprocess)

        graph.add_edge(START, "preprocess")
        graph.add_edge("data_reader", "postprocess")
        graph.add_edge("postprocess", END)

        graph.add_conditional_edges(
            "preprocess",
            self.route_after_preprocess,
            {
                "continue": "memory_check",
                "finish": "postprocess",
            },
        )

        graph.add_conditional_edges(
            "memory_check",
            self.route_after_memory_check,
            {
                "answer": "postprocess",
                "lookup": "data_reader",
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
        rule_intent = self._rule_based_detect_intent(query)
        intent = (
            rule_intent
            if rule_intent == "unknown"
            else self._sklearn_detect_intent(query)
            or self._llm_detect_intent(query, history_context)
            or rule_intent
        )

        if intent == "unknown":
            answer = self._llm_conversational_response(query, history_context)
            return {
                "query": query,
                "intent": intent,
                "filters": {},
                "selected_worker": None,
                "status": "success",
                "error": None,
                "final_answer": answer,
                "messages": [
                    AIMessage(
                        content="Supervisor handled conversational intent directly."
                    )
                ],
            }

        filters = self._llm_extract_filters(query, history_context)

        return {
            "query": query,
            "intent": intent,
            "filters": filters,
            "selected_worker": None,
            "status": "running",
            "error": None,
            "messages": [
                AIMessage(
                    content=(
                        f"Supervisor prepared routing for intent={intent} "
                        f"and filters={filters}"
                    )
                )
            ],
        }

    def route_after_preprocess(self, state: SupervisorState) -> str:
        if state["status"] == "failed" or state["final_answer"]:
            return "finish"

        return "continue"

    def memory_check(self, state: SupervisorState) -> dict[str, Any]:
        history_context = self._format_previous_messages(state["previous_messages"])
        answer = self._llm_answer_from_memory(state["query"], history_context)

        if answer:
            return {
                "final_answer": answer,
                "selected_worker": None,
                "status": "success",
                "messages": [
                    AIMessage(content="Supervisor answered from conversation memory.")
                ],
            }

        return {
            "messages": [
                AIMessage(content="Conversation memory was insufficient; routing to worker.")
            ]
        }

    def route_after_memory_check(self, state: SupervisorState) -> str:
        if state["final_answer"]:
            return "answer"

        return "lookup"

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
            "selected_worker": "data_reader",
            "selected_workers": ["data_reader"],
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

            data = parse_agent_response(response.content)
            intent = data.get("intent")

            if intent in {
                "search",
                "extract",
                "summarize",
                "aggregate",
                "compare",
                "filter",
                "unknown",
            }:
                print(f"LLM intent detector selected: {intent}")
                return intent

            print(f"LLM intent detector returned invalid intent: {intent}")
            return None
        except Exception as error:
            print(f"LLM intent detector failed; using rule-based fallback. Error: {error}")
            return None

    def _sklearn_detect_intent(self, query: str) -> Intent | None:
        if not self.intent_classifier.is_available:
            return None

        prediction = self.intent_classifier.predict(query)

        if not prediction:
            return None

        print(
            "sklearn intent classifier used. "
            f"label={prediction.label}, confidence={prediction.percentage}"
        )

        if prediction.confidence >= self.intent_classifier.min_confidence:
            print(f"sklearn intent classifier selected: {prediction.label}")
            return prediction.label  # type: ignore[return-value]

        print(
            "sklearn intent classifier confidence below threshold; "
            "falling back to LLM."
        )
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

            data = parse_agent_response(response.content)
            filters = data.get("filters", {})

            if isinstance(filters, dict):
                print(f"LLM filter extractor extracted: {filters}")
                return filters

            print(f"LLM filter extractor returned invalid filters: {filters}")
            return {}
        except Exception as error:
            print(f"LLM filter extractor failed; continuing without filters. Error: {error}")
            return {}

    def _llm_conversational_response(
        self,
        query: str,
        history_context: str,
    ) -> str:
        prompt = self.prompt_registry.render(
            "graph_conversational_agent",
            query=query,
            history=history_context,
        )
        messages = [{"role": "user", "content": prompt}]

        fallback = (
            "I am a LangGraph data analyst agent. I can answer conversational "
            "questions directly, and I can route document, CSV, or SQL-style "
            "data questions to the right worker."
        )

        try:
            response = call_llm(messages)
            model = getattr(llm_client, "model", "unknown")
            print(f"LLM conversational responder used. model={model}")
            print_token_usage(response.usage, response.elapsed_seconds)

            data = parse_agent_response(response.content)
            answer = data.get("answer")

            if isinstance(answer, str) and answer.strip():
                return answer.strip()

            print(f"LLM conversational responder returned invalid answer: {answer}")
            return fallback
        except Exception as error:
            print(f"LLM conversational responder failed. Error: {error}")
            return fallback

    def _llm_answer_from_memory(
        self,
        query: str,
        history_context: str,
    ) -> str | None:
        if history_context == "No previous messages.":
            return None

        prompt = self.prompt_registry.render(
            "graph_memory_answer",
            query=query,
            history=history_context,
        )
        messages = [{"role": "user", "content": prompt}]

        try:
            response = call_llm(messages)
            model = getattr(llm_client, "model", "unknown")
            print(f"LLM memory answer checker used. model={model}")
            print_token_usage(response.usage, response.elapsed_seconds)

            data = parse_agent_response(response.content)
            can_answer = data.get("can_answer")
            answer = data.get("answer")

            if can_answer is True and isinstance(answer, str) and answer.strip():
                print("LLM memory answer checker selected memory answer.")
                return answer.strip()

            print("LLM memory answer checker requested fresh lookup.")
            return None
        except Exception as error:
            print(f"LLM memory answer checker failed. Error: {error}")
            return None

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

            data = parse_agent_response(response.content)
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

        data_terms = [
            "invoice",
            "contract",
            "policy",
            "document",
            "csv",
            "table",
            "row",
            "rows",
            "database",
            "sql",
            "supplier",
            "client",
            "payment",
            "due date",
            "warranty",
            "confidentiality",
            "termination",
            "total amount",
        ]

        action_terms = [
            "find",
            "search",
            "show",
            "extract",
            "summarize",
            "analyze",
            "compare",
            "filter",
            "count",
            "calculate",
            "what is",
            "what are",
            "how many",
            "how much",
        ]

        conversational_terms = [
            "hello",
            "hi",
            "hey",
            "my name is",
            "i am",
            "i'm",
            "working on",
            "thanks",
            "thank you",
        ]

        is_data_query = any(term in normalized for term in data_terms)
        has_action = any(term in normalized for term in action_terms)
        is_conversational = any(term in normalized for term in conversational_terms)

        if is_conversational and not is_data_query and not has_action:
            return "unknown"

        if any(term in normalized for term in ["sum", "total", "average", "count"]):
            return "aggregate"

        if any(term in normalized for term in ["extract", "pull out", "fields"]):
            return "extract"

        if any(term in normalized for term in ["summarize", "summary", "recap"]):
            return "summarize"

        if any(term in normalized for term in ["compare", "difference", "versus", "vs"]):
            return "compare"

        if any(term in normalized for term in ["filter", "where", "only"]):
            return "filter"

        if not is_data_query and not has_action:
            return "unknown"

        return "search"
