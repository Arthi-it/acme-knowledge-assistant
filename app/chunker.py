def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk_words = words[i:i+chunk_size]
        if not chunk_words:
            continue

        chunks.append(" ".join(chunk_words))

        if len(chunk_words) < chunk_size:
            break

    return chunks