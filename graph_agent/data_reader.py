import csv
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from agent import call_llm, llm_client, parse_agent_response, print_token_usage
from graph_agent.state import DataReaderState, DataSource
from langgraph.graph import END, START, StateGraph
from prompts.registry import PromptRegistry
from rag.database import transaction
from rag.service import RAGService


class DataReaderAgent:
    AVAILABLE_SOURCES: set[DataSource] = {"rag", "csv", "sql"}
    DEFAULT_CSV_PATH = Path("sample_documents/invoices.csv")

    def __init__(self) -> None:
        self.prompt_registry = PromptRegistry("prompts")

    def build_graph(self):
        graph = StateGraph(DataReaderState)

        graph.add_node("parse_query", self.parse_query)
        graph.add_node("decide_source", self.decide_source)
        graph.add_node("generate_query", self.generate_query)
        graph.add_node("execute_query", self.execute_query)
        graph.add_node("check_result", self.check_result)
        graph.add_node("format_response", self.format_response)

        graph.add_edge(START, "parse_query")
        graph.add_edge("parse_query", "decide_source")
        graph.add_edge("decide_source", "generate_query")
        graph.add_edge("generate_query", "execute_query")
        graph.add_edge("execute_query", "check_result")
        graph.add_edge("format_response", END)

        graph.add_conditional_edges(
            "check_result",
            self.route_after_check,
            {
                "success": "format_response",
                "retry": "generate_query",
                "fallback": "decide_source",
                "failed": END,
            },
        )

        return graph.compile()

    def parse_query(self, state: DataReaderState) -> dict[str, Any]:
        query = state["query"].strip()

        if not query:
            return {
                "error": "Query cannot be empty",
                "status": "failed",
            }

        return {
            "query": query,
            "error": None,
            "status": "pending",
        }

    def decide_source(self, state: DataReaderState) -> dict[str, Any]:
        query = state["query"].lower()
        tried = set(state["sources_tried"])

        rule_source = self._rule_based_source_override(query)
        if rule_source and rule_source not in tried:
            return {
                "selected_source": rule_source,
                "sources_tried": [rule_source],
            }

        llm_source = self._llm_decide_source(state["query"])
        if llm_source and llm_source not in tried:
            selected = llm_source
            return {
                "selected_source": selected,
                "sources_tried": [selected],
            }

        if any(term in query for term in [
            "invoice",
            "contract",
            "policy",
            "document",
            "confidentiality",
            "warranty",
            "termination",
            "payment due date",
        ]):
            preferred: list[DataSource] = ["rag", "sql", "csv"]
        elif any(term in query for term in [
            "csv",
            "file",
            "table",
            "rows",
            "spreadsheet",
        ]):
            preferred = ["csv", "sql", "rag"]
        elif any(term in query for term in [
            "database",
            "sql",
            "customer",
            "order",
            "orders",
            "record",
        ]):
            preferred = ["sql", "csv", "rag"]
        else:
            preferred = ["rag", "sql", "csv"]

        selected = self._first_available_source(preferred, tried)

        return {
            "selected_source": selected,
            "sources_tried": [selected],
        }

    def generate_query(self, state: DataReaderState) -> dict[str, Any]:
        selected_source = state["selected_source"]
        query = state["query"]

        if selected_source is None:
            return {
                "error": "No data source selected",
                "status": "failed",
            }

        if selected_source == "rag":
            generated_query = query
        elif selected_source == "csv":
            generated_query = f"csv_query: {query}"
        elif selected_source == "sql":
            generated_query = f"sql_query: {query}"
        else:
            return {
                "error": f"Unsupported data source: {selected_source}",
                "status": "failed",
            }

        return {
            "generated_query": generated_query,
            "error": None,
            "status": "pending",
        }

    def execute_query(self, state: DataReaderState) -> dict[str, Any]:
        selected_source = state["selected_source"]
        generated_query = state["generated_query"]

        if selected_source is None or generated_query is None:
            return {
                "error": "Missing source or generated query",
                "status": "failed",
            }

        try:
            if selected_source == "rag":
                with transaction() as db:
                    context = RAGService(db).get_context(generated_query, top_k=3)

                if not context:
                    return {
                        "result": None,
                        "error": "No relevant RAG documents found",
                        "status": "retry",
                        "retry_count": state["retry_count"] + 1,
                    }

                return {
                    "result": {
                        "source": "rag",
                        "data": context,
                    },
                    "error": None,
                    "status": "success",
                }

            if selected_source == "csv":
                csv_result = self._execute_csv_query(generated_query)
                return {
                    "result": {
                        "source": "csv",
                        "data": csv_result,
                    },
                    "error": None,
                    "status": "success",
                }

            if selected_source == "sql":
                return {
                    "result": {
                        "source": "sql",
                        "data": {
                            "message": "Demo SQL result",
                            "query": generated_query,
                        },
                    },
                    "error": None,
                    "status": "success",
                }

            return {
                "error": f"Unsupported data source: {selected_source}",
                "status": "failed",
            }

        except Exception as error:
            return {
                "result": None,
                "error": str(error),
                "status": "retry",
                "retry_count": state["retry_count"] + 1,
            }

    def check_result(self, state: DataReaderState) -> dict[str, Any]:
        if state["result"] is not None and state["error"] is None:
            return {
                "status": "success",
            }

        if state["error"] and state["retry_count"] < state["max_retries"]:
            return {
                "status": "retry",
            }

        if state["error"]:
            return {
                "status": "fallback",
            }

        return {
            "error": "No result returned",
            "status": "fallback",
        }

    def route_after_check(self, state: DataReaderState) -> str:
        status = state["status"]

        if status == "success":
            return "success"

        if status == "retry":
            return "retry"

        if status == "fallback":
            if set(state["sources_tried"]) < self.AVAILABLE_SOURCES:
                return "fallback"
            return "failed"

        return "failed"

    def format_response(self, state: DataReaderState) -> dict[str, Any]:
        result = state["result"]

        if result is None:
            return {
                "final_answer": state["error"] or "No result available.",
                "status": "failed",
            }

        source = result.get("source")
        data = result.get("data")

        if source == "rag":
            answer = (
                "Retrieved relevant document context:\n\n"
                f"{data}"
            )
        elif source == "csv":
            answer = f"CSV worker result: {data}"
        elif source == "sql":
            answer = f"SQL worker result: {data}"
        else:
            answer = f"Result: {result}"

        return {
            "final_answer": answer,
            "status": "success",
        }

    def _execute_csv_query(self, generated_query: str) -> dict[str, Any]:
        query = generated_query.removeprefix("csv_query:").strip()
        rows = self._load_csv_rows(self.DEFAULT_CSV_PATH)

        if not rows:
            raise ValueError(f"No rows found in CSV file: {self.DEFAULT_CSV_PATH}")

        filtered_rows = self._filter_csv_rows(rows, query)
        normalized_query = query.lower()

        if "count" in normalized_query:
            return {
                "file": str(self.DEFAULT_CSV_PATH),
                "operation": "count",
                "row_count": len(filtered_rows),
                "filters_applied": len(filtered_rows) != len(rows),
            }

        if any(term in normalized_query for term in [
            "total",
            "sum",
            "price",
            "amount",
            "cost",
        ]):
            total = sum(self._safe_float(row.get("total_amount")) for row in filtered_rows)
            return {
                "file": str(self.DEFAULT_CSV_PATH),
                "operation": "sum_total_amount",
                "row_count": len(filtered_rows),
                "total_amount": round(total, 2),
                "currency": self._single_value_or_mixed(filtered_rows, "currency"),
                "filters_applied": len(filtered_rows) != len(rows),
                "rows": filtered_rows[:5],
            }

        if "average" in normalized_query or "avg" in normalized_query:
            total = sum(self._safe_float(row.get("total_amount")) for row in filtered_rows)
            average = total / len(filtered_rows) if filtered_rows else 0
            return {
                "file": str(self.DEFAULT_CSV_PATH),
                "operation": "average_total_amount",
                "row_count": len(filtered_rows),
                "average_total_amount": round(average, 2),
                "currency": self._single_value_or_mixed(filtered_rows, "currency"),
                "filters_applied": len(filtered_rows) != len(rows),
                "rows": filtered_rows[:5],
            }

        return {
            "file": str(self.DEFAULT_CSV_PATH),
            "operation": "preview_rows",
            "columns": list(rows[0].keys()),
            "row_count": len(filtered_rows),
            "filters_applied": len(filtered_rows) != len(rows),
            "rows": filtered_rows[:5],
        }

    @staticmethod
    def _load_csv_rows(path: Path) -> list[dict[str, str]]:
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        with path.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    @staticmethod
    def _filter_csv_rows(
        rows: list[dict[str, str]],
        query: str,
    ) -> list[dict[str, str]]:
        normalized_query = query.lower()
        searchable_columns = [
            "invoice_id",
            "supplier",
            "client",
            "issue_date",
            "due_date",
            "status",
            "category",
            "currency",
        ]

        matches = [
            row
            for row in rows
            if any(
                row.get(column, "").lower() in normalized_query
                for column in searchable_columns
                if row.get(column)
            )
        ]

        return matches or rows

    @staticmethod
    def _safe_float(value: str | None) -> float:
        if value is None:
            return 0.0

        try:
            return float(value)
        except ValueError:
            return 0.0

    @staticmethod
    def _single_value_or_mixed(rows: list[dict[str, str]], column: str) -> str:
        values = {row.get(column, "") for row in rows if row.get(column)}

        if len(values) == 1:
            return next(iter(values))

        return "mixed"

    @staticmethod
    def _rule_based_source_override(query: str) -> DataSource | None:
        has_iso_date = bool(re.search(r"\b\d{4}-\d{2}-\d{2}\b", query))
        invoice_row_terms = [
            "invoice",
            "price",
            "amount",
            "status",
            "supplier",
            "client",
            "row",
            "date",
        ]
        csv_terms = [
            "csv",
            "spreadsheet",
            "table",
            "rows",
        ]

        if any(term in query for term in csv_terms):
            return "csv"

        if has_iso_date and any(term in query for term in invoice_row_terms):
            return "csv"

        return None

    def _llm_decide_source(self, query: str) -> DataSource | None:
        prompt = self.prompt_registry.render("source_classifier", query=query)

        messages = [
            {"role": "user", "content": prompt},
        ]

        try:
            response = call_llm(messages)
            model = getattr(llm_client, "model", "unknown")
            print(f"LLM source classifier used. model={model}")
            print_token_usage(response.usage, response.elapsed_seconds)

            data = parse_agent_response(response.content)
            source = data.get("source")

            if source in self.AVAILABLE_SOURCES:
                print(f"LLM source classifier selected: {source}")
                return source

            print(f"LLM source classifier returned invalid source: {source}")
            return None
        except Exception as error:
            print(f"LLM source classifier failed; using rule-based fallback. Error: {error}")
            return None

    def _first_available_source(
        self,
        preferred_sources: list[DataSource],
        tried: set[str],
    ) -> DataSource:
        for source in preferred_sources:
            if source not in tried:
                return source

        for source in self.AVAILABLE_SOURCES:
            if source not in tried:
                return source

        return preferred_sources[0]
