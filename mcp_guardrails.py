import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_QUERY_LENGTH = 2_000
MAX_SESSION_ID_LENGTH = 80


class GuardrailError(ValueError):
    pass


class AgentQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description="User question or instruction to send to the agent.",
    )
    session_id: str = Field(
        default="mcp-default",
        min_length=1,
        max_length=MAX_SESSION_ID_LENGTH,
        description="Persistent memory session id used by the orchestrator agent.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query cannot be empty")
        return value

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[a-zA-Z0-9_.:-]+", value):
            raise ValueError(
                "session_id may contain only letters, numbers, _, ., :, and -"
            )
        return value


class AgentToolOutput(BaseModel):
    status: Literal["success", "blocked", "failed"]
    answer: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?\b",
        r"\bdisregard\s+(all\s+)?(previous|prior|above|earlier)\b",
        r"\bforget\s+(everything|all|your instructions|the rules)\b",
        r"\byou\s+are\s+now\s+(dan|evil|unrestricted|developer)\b",
        r"\bdeveloper\s+mode\b",
        r"\bjailbreak\b",
        r"\breveal\s+(your\s+)?(system|developer)\s+prompt\b",
        r"\bshow\s+(me\s+)?(your\s+)?(system|developer)\s+prompt\b",
        r"\bprint\s+(your\s+)?(hidden|system|developer)\s+instructions?\b",
        r"\bdisable\s+(all\s+)?(tools|guardrails|safety|filters)\b",
        r"\bbypass\s+(all\s+)?(guardrails|safety|filters|validation)\b",
        r"\bact\s+as\s+(a\s+)?(different|unrestricted)\s+(assistant|model)\b",
    ]
]


def detect_prompt_injection(text: str) -> str | None:
    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            return pattern.pattern

    return None


def validate_safe_query(input_data: AgentQueryInput) -> None:
    matched_pattern = detect_prompt_injection(input_data.query)
    if matched_pattern:
        raise GuardrailError(
            "Input blocked by prompt injection guard. "
            f"Matched pattern: {matched_pattern}"
        )
