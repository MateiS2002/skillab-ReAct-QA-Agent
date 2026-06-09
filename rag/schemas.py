from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class DocumentExtraction(BaseModel):
    filename: str
    content: str
    doc_type: Literal["invoice", "contract", "report", "letter", "other"]
    extra_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def content_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Content cannot be empty")
        return value

    @field_validator("doc_type", mode="before")
    @classmethod
    def validate_doc_type(cls, value: Any) -> Any:
        allowed = {"invoice", "contract", "report", "letter", "other"}
        return value if value in allowed else "other"



class DocumentChunkData(BaseModel):
    document_id: int | None = None
    chunk_index: int = Field(ge=0)
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def content_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Content cannot be empty")
        return value



class ExtractionResult(BaseModel):
    success: bool
    document: DocumentExtraction | None = None
    error: str | None = None