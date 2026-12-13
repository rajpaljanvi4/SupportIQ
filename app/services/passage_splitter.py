
def split_into_passages(
    text: str,
    max_words: int = 100,
    overlap_words: int = 20,
) -> list[str]:
    if max_words < 1:
        raise ValueError("max_words must be at least 1")

    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError(
            "overlap_words must be >= 0 and smaller than max_words"
        )

    words = text.split()

    if not words:
        return []

    passages = []
    step = max_words - overlap_words

    for start in range(0, len(words), step):
        passage_words = words[start : start + max_words]

        if passage_words:
            passages.append(" ".join(passage_words))

        if start + max_words >= len(words):
            break

    return passages
