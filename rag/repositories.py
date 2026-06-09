from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from rag.models import Document, DocumentChunk


class DocumentRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        filename: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        document = Document(
            filename=filename,
            content=content,
            document_metadata=metadata or {},
        )
        self.db.add(document)
        self.db.flush()
        return document

    def get_by_id(self, document_id: int) -> Document | None:
        return self.db.get(Document, document_id)

    def get_by_filename(self, filename: str) -> Document | None:
        stmt = select(Document).where(Document.filename == filename)
        return self.db.execute(stmt).scalar_one_or_none()

    def list_all(self) -> list[Document]:
        stmt = select(Document).order_by(Document.created_at.desc())
        return list(self.db.execute(stmt).scalars())


class ChunkRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        document_id: int,
        chunk_index: int,
        content: str,
        embedding: list[float],
    ) -> DocumentChunk:
        chunk = DocumentChunk(
            document_id=document_id,
            chunk_index=chunk_index,
            content=content,
            embedding=embedding,
        )
        self.db.add(chunk)
        self.db.flush()
        return chunk

    def create_batch(
        self,
        document_id: int,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> list[DocumentChunk]:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have the same length")

        chunk_models = [
            DocumentChunk(
                document_id=document_id,
                chunk_index=index,
                content=content,
                embedding=embedding,
            )
            for index, (content, embedding) in enumerate(zip(chunks, embeddings))
        ]

        self.db.add_all(chunk_models)
        self.db.flush()
        return chunk_models

    def get_by_document_id(self, document_id: int) -> list[DocumentChunk]:
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )
        return list(self.db.execute(stmt).scalars())

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[tuple[DocumentChunk, float]]:
        similarity = (
            1 - DocumentChunk.embedding.cosine_distance(query_embedding)
        ).label("score")

        stmt = (
            select(DocumentChunk, similarity)
            .options(joinedload(DocumentChunk.document))
            .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )

        rows = self.db.execute(stmt).all()
        return [(chunk, float(score)) for chunk, score in rows]
