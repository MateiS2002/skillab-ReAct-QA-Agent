from pathlib import Path

from rag.chunker import split_text
from rag.database import transaction
from rag.embeddings import embed_texts
from rag.loaders import load_document
from rag.repositories import ChunkRepository, DocumentRepository
from rag.schemas import DocumentExtraction, ExtractionResult


def process_document(path: str | Path) -> ExtractionResult:
    path = Path(path)

    try:
        content = load_document(path)
        chunks = split_text(content)
        embeddings = embed_texts(chunks)

        metadata = {
            "source_path": str(path),
            "chunk_count": len(chunks),
        }

        extraction = DocumentExtraction(
            filename=path.name,
            content=content,
            doc_type="other",
            extra_metadata=metadata,
        )

        with transaction() as db:
            document_repo = DocumentRepository(db)
            chunk_repo = ChunkRepository(db)

            existing = document_repo.get_by_filename(path.name)
            if existing is not None:
                return ExtractionResult(success=True, document=extraction)

            document = document_repo.create(
                filename=extraction.filename,
                content=extraction.content,
                metadata={
                    "doc_type": extraction.doc_type,
                    **extraction.extra_metadata,
                },
            )
            chunk_repo.create_batch(
                document_id=document.id,
                chunks=chunks,
                embeddings=embeddings,
            )

        return ExtractionResult(success=True, document=extraction)
    except Exception as error:
        return ExtractionResult(success=False, error=str(error))
