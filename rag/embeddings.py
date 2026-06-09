from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def embed_text(text: str) -> list[float]:
    text = text.strip()

    if not text:
        raise ValueError("Text cannot be empty")

    model = get_embedding_model()
    embedding = model.encode(text, convert_to_numpy=True)

    return embedding.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        raise ValueError("Texts cannot be empty")

    cleaned_texts = [text.strip() for text in texts]

    if any(not text for text in cleaned_texts):
        raise ValueError("Text cannot contain empty values")

    model = get_embedding_model()
    embeddings = model.encode(cleaned_texts, convert_to_numpy=True)

    return [embedding.tolist() for embedding in embeddings]
