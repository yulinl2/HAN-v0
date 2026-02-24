"""Tests for han.tools.embedder."""
import pytest
from han.tools.embedder import cosine_similarity, mean_pairwise_similarity


def test_identical_texts():
    sim = cosine_similarity("hello world", "hello world")
    assert sim == pytest.approx(1.0, abs=1e-6)


def test_different_texts():
    sim = cosine_similarity("cat dog", "table chair")
    assert 0.0 <= sim <= 1.0


def test_empty_text():
    sim = cosine_similarity("", "hello")
    assert sim == pytest.approx(0.0)


def test_mean_pairwise_single():
    result = mean_pairwise_similarity(["hello world"])
    assert result == 0.0


def test_mean_pairwise_identical():
    result = mean_pairwise_similarity(["hello world", "hello world"])
    assert result == pytest.approx(1.0, abs=1e-6)


def test_mean_pairwise_multiple():
    texts = ["apple banana", "cherry date", "apple banana"]
    result = mean_pairwise_similarity(texts)
    assert 0.0 <= result <= 1.0
