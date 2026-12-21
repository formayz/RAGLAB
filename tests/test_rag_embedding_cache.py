"""Unit tests for the shared embedding model cache."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

import api.rag_retriever_ppa as rag


@pytest.fixture
def model_factory(monkeypatch):
    monkeypatch.setattr(rag, "_shared_models", {})

    def fake_model(*args, **kwargs):
        model = MagicMock()
        model.get_sentence_embedding_dimension.return_value = 768
        return model

    factory = MagicMock(side_effect=fake_model)
    monkeypatch.setattr(rag, "SentenceTransformer", factory)

    return factory


def load_model(name="test-e5", dimension=768):
    return rag.get_shared_embedding_model(
        name, "cpu", True, dimension
    )


def test_reuses_embedding_model(model_factory):
    first_model, _ = load_model()
    second_model, _ = load_model()

    assert first_model is second_model
    assert model_factory.call_count == 1


def test_reuses_embedding_lock(model_factory):
    _, first_lock = load_model()
    _, second_lock = load_model()

    assert first_lock is second_lock


def test_concurrent_initialization_is_unique(model_factory):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: load_model(), range(8))
        )

    model, lock = results[0]

    assert all(item[0] is model for item in results)
    assert all(item[1] is lock for item in results)
    assert model_factory.call_count == 1


def test_different_configurations_are_isolated(model_factory):
    first_model, first_lock = load_model("test-e5")
    second_model, second_lock = load_model("test-e5-other")

    assert first_model is not second_model
    assert first_lock is not second_lock
    assert model_factory.call_count == 2


def test_incompatible_dimension_is_rejected(model_factory):
    with pytest.raises(ValueError):
        load_model(dimension=1024)


def test_incompatible_model_is_not_cached(model_factory):
    valid_model, valid_lock = load_model()

    with pytest.raises(ValueError):
        load_model(dimension=1024)

    assert ("test-e5", "cpu", True, 1024) not in rag._shared_models

    model, lock = load_model()

    assert model is valid_model
    assert lock is valid_lock
    assert len(rag._shared_models) == 1
