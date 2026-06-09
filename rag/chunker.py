def split_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    if not text:
        raise ValueError("Text is empty")
    if chunk_size <= 0:
        raise ValueError("Chunk size must be non-negative and greater than 0")
    if overlap < 0:
        raise ValueError("Overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("Overlap must be less than chunk size")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks