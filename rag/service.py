from sqlalchemy.orm import Session

from rag.embeddings import embed_text
from rag.models import DocumentChunk
from rag.repositories import ChunkRepository


DEFAULT_TOP_K = 3
DEFAULT_THRESHOLD = 0.3


class RAGService:
    def __init__(self, db: Session) -> None:
        self.chunk_repo = ChunkRepository(db)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[tuple[DocumentChunk, float]]:
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        query_embedding = embed_text(query)
        return self.chunk_repo.similarity_search(query_embedding, top_k=top_k)

    def get_context(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> str:
        results = self.search(query, top_k=top_k)
        relevant_results = [
            (chunk, score) for chunk, score in results if score >= threshold
        ]

        if not relevant_results:
            return ""

        return "\n\n".join(
            self._format_chunk(chunk, score) for chunk, score in relevant_results
        )

    @staticmethod
    def _format_chunk(chunk: DocumentChunk, score: float) -> str:
        filename = chunk.document.filename if chunk.document else "unknown"
        return (
            f"[{filename} | chunk {chunk.chunk_index} | score {score:.2f}]\n"
            f"{chunk.content}"
        )
