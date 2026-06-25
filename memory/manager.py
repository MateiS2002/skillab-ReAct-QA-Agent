import json
from dataclasses import dataclass

from agent import call_llm, llm_client, print_token_usage
from memory.models import ChatMessage
from memory.repositories import MemoryRepository
from prompts.registry import PromptRegistry
from rag.database import transaction


@dataclass(frozen=True)
class MemoryContext:
    summary: str
    recent_messages: list[dict[str, str]]

    def to_prompt_messages(self) -> list[dict[str, str]]:
        messages = []
        if self.summary:
            messages.append(
                {
                    "role": "summary",
                    "content": self.summary,
                }
            )
        messages.extend(self.recent_messages)
        return messages


class PersistentSummaryMemory:
    def __init__(
        self,
        window_size: int = 6,
        summarize_threshold: int = 10,
    ) -> None:
        self.window_size = window_size
        self.summarize_threshold = summarize_threshold
        self.prompt_registry = PromptRegistry("prompts")

    def load_context(self, session_id: str) -> MemoryContext:
        with transaction() as db:
            repo = MemoryRepository(db)
            session = repo.get_or_create_session(session_id)
            recent_messages = repo.latest_messages(session_id, self.window_size)

            return MemoryContext(
                summary=session.summary,
                recent_messages=self._messages_to_dicts(recent_messages),
            )

    def save_message(self, session_id: str, role: str, content: str) -> None:
        with transaction() as db:
            MemoryRepository(db).add_message(session_id, role, content)

    def save_turn(self, session_id: str, user_input: str, assistant_output: str) -> None:
        with transaction() as db:
            repo = MemoryRepository(db)
            repo.add_message(session_id, "user", user_input)
            repo.add_message(session_id, "assistant", assistant_output)

        self.maybe_summarize(session_id)

    def clear(self, session_id: str) -> None:
        with transaction() as db:
            MemoryRepository(db).clear_session(session_id)

    def maybe_summarize(self, session_id: str) -> bool:
        with transaction() as db:
            repo = MemoryRepository(db)
            session = repo.get_or_create_session(session_id)
            unsummarized = repo.unsummarized_messages(session_id)

            if len(unsummarized) < self.summarize_threshold:
                return False

            messages_to_summarize = unsummarized[:-self.window_size]
            if not messages_to_summarize:
                return False

            previous_summary = session.summary
            summarized_until_message_id = messages_to_summarize[-1].id
            message_snapshots = self._messages_to_dicts(messages_to_summarize)

        new_summary = self._summarize(
            previous_summary=previous_summary,
            messages=message_snapshots,
        )

        with transaction() as db:
            repo = MemoryRepository(db)
            repo.update_summary(
                session_id=session_id,
                summary=new_summary,
                summarized_until_message_id=summarized_until_message_id,
            )

        print(
            "Persistent memory summarized "
            f"{len(messages_to_summarize)} messages for session={session_id}."
        )
        return True

    def _summarize(
        self,
        previous_summary: str,
        messages: list[dict[str, str]],
    ) -> str:
        rendered_messages = "\n".join(
            f"{message['role'].title()}: {message['content']}" for message in messages
        )
        prompt = self.prompt_registry.render(
            "memory_summary",
            previous_summary=previous_summary or "No previous summary.",
            messages=rendered_messages,
        )

        response = call_llm([{"role": "user", "content": prompt}])
        model = getattr(llm_client, "model", "unknown")
        print(f"LLM memory summarizer used. model={model}")
        print_token_usage(response.usage, response.elapsed_seconds)

        data = self._parse_json_response(response.content)
        summary = data.get("summary")

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Memory summarizer returned an invalid summary.")

        return summary.strip()

    @staticmethod
    def _messages_to_dicts(messages: list[ChatMessage]) -> list[dict[str, str]]:
        return [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in messages
        ]

    @staticmethod
    def _parse_json_response(raw_response: str) -> dict:
        cleaned = raw_response.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.removeprefix("```json").removeprefix("```")
            cleaned = cleaned.removesuffix("```").strip()

        return json.loads(cleaned)
