
import pytest

from app.services.passage_splitter import split_into_passages


def test_empty_text_returns_empty_list():
    assert split_into_passages("") == []


def test_short_text_returns_one_passage():
    text = "Customer cannot access their account."
    assert split_into_passages(text) == [text]


def test_passages_respect_word_limit():
    text = " ".join(f"word{i}" for i in range(250))

    passages = split_into_passages(
        text,
        max_words=100,
        overlap_words=20,
    )

    assert len(passages) == 3
    assert all(len(passage.split()) <= 100 for passage in passages)


def test_adjacent_passages_overlap():
    text = " ".join(f"word{i}" for i in range(150))

    passages = split_into_passages(
        text,
        max_words=100,
        overlap_words=20,
    )

    assert passages[0].split()[-20:] == passages[1].split()[:20]


def test_invalid_overlap_raises_error():
    with pytest.raises(ValueError):
        split_into_passages(
            "some text",
            max_words=10,
            overlap_words=10,
        )
