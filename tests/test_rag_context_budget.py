"""Pruebas del presupuesto de contexto del agente PPA."""

from copy import deepcopy

import pytest

from api.rag_context_budget import (
    ContextBudgetError,
    apply_context_budget,
    count_tokens,
    group_chunk_indices,
    validate_budget_config,
)


def make_config(**changes):
    config = {
        "enabled": True,
        "tokenizer": "cl100k_base",
        "count_is_estimated": True,
        "max_prompt_tokens": 4096,
        "max_evidence_tokens": 8192,
        "max_question_history_tokens": 1024,
        "reserved_output_tokens": 2048,
        "safety_margin_tokens": 1024,
        "preserve_complete_chunks": True,
        "preserve_table_groups": True,
    }

    config.update(changes)

    if "max_total_tokens" not in changes:
        config["max_total_tokens"] = sum(
            config[key]
            for key in (
                "max_prompt_tokens",
                "max_evidence_tokens",
                "max_question_history_tokens",
                "reserved_output_tokens",
                "safety_margin_tokens",
            )
        )

    return config


def make_chunk(
    text,
    element_type="narrative",
    source="documento.pdf",
    element_id=None,
    part=None,
):
    return {
        "text": text,
        "score": 0.85,
        "metadata": {
            "source": source,
            "element_type": element_type,
            "element_id": element_id,
            "table_part": part,
        },
    }


def render_context(chunks):
    return "\n\n".join(
        f"[F{index}] {chunk['text']}"
        for index, chunk in enumerate(
            chunks,
            start=1,
        )
    )


def run_budget(chunks, config=None):
    return apply_context_budget(
        chunks=chunks,
        prompt="Usar evidencia documental.",
        question_history="Cual es el resultado?",
        config=config or make_config(),
        render_context=render_context,
    )


def test_valid_configuration():
    validate_budget_config(make_config())


@pytest.mark.parametrize(
    "changes",
    [
        {"max_total_tokens": 100},
        {"max_prompt_tokens": 0},
        {"max_evidence_tokens": -1},
        {"reserved_output_tokens": True},
        {"safety_margin_tokens": 1.5},
        {"enabled": "true"},
        {"tokenizer": ""},
        {"tokenizer": None},
        {"count_is_estimated": False},
        {"preserve_complete_chunks": False},
        {"preserve_table_groups": False},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(ContextBudgetError):
        validate_budget_config(
            make_config(**changes)
        )


def test_empty_configuration():
    with pytest.raises(ContextBudgetError):
        validate_budget_config({})


def test_empty_text():
    assert count_tokens("") == 0


def test_normal_text():
    assert count_tokens("Peste porcina africana") > 0


def test_unicode_text():
    assert count_tokens("OR 1.15; p < 0.0001; edad >= 5") > 0


def test_special_token_text():
    assert count_tokens("<|endoftext|>") > 0


def test_invalid_text():
    with pytest.raises(ContextBudgetError):
        count_tokens(None)


def test_narrative_groups():
    chunks = [
        make_chunk("Primero"),
        make_chunk("Segundo"),
    ]

    assert group_chunk_indices(chunks) == [
        [0],
        [1],
    ]


def test_nonconsecutive_table_parts():
    chunks = [
        make_chunk("Parte 1", "table", element_id="T1", part=1),
        make_chunk("Narrativa"),
        make_chunk("Parte 2", "table", element_id="T1", part=2),
    ]

    assert group_chunk_indices(chunks) == [
        [0, 2],
        [1],
    ]


def test_tables_from_different_documents():
    chunks = [
        make_chunk("Tabla A", "table", "a.pdf", "T1"),
        make_chunk("Tabla B", "table", "b.pdf", "T1"),
    ]

    assert group_chunk_indices(chunks) == [
        [0],
        [1],
    ]


def test_different_tables_same_document():
    chunks = [
        make_chunk("Tabla A", "table", element_id="T1"),
        make_chunk("Tabla B", "table", element_id="T2"),
    ]

    assert group_chunk_indices(chunks) == [
        [0],
        [1],
    ]


@pytest.mark.parametrize(
    "source,element_id",
    [
        (None, "T1"),
        ("documento.pdf", None),
        ("", "T1"),
    ],
)
def test_table_missing_identity(source, element_id):
    chunks = [
        make_chunk(
            "Tabla",
            "table",
            source,
            element_id,
        )
    ]

    with pytest.raises(ContextBudgetError):
        group_chunk_indices(chunks)


def test_all_chunks_fit():
    chunks = [
        make_chunk("Evidencia uno"),
        make_chunk("Evidencia dos"),
    ]

    result = run_budget(chunks)

    assert result.selected_chunks == chunks
    assert result.retrieved_count == 2
    assert result.selected_count == 2
    assert result.excluded_count == 0
    assert result.warnings == []


def test_exact_evidence_limit():
    chunks = [
        make_chunk("Resultado epidemiologico")
    ]

    limit = count_tokens(
        render_context(chunks)
    )

    result = run_budget(
        chunks,
        make_config(max_evidence_tokens=limit),
    )

    assert result.selected_count == 1
    assert result.evidence_tokens == limit


def test_excludes_large_chunk():
    chunks = [
        make_chunk("Evidencia breve"),
        make_chunk(" contenido" * 500),
    ]

    limit = count_tokens(
        render_context(chunks[:1])
    )

    result = run_budget(
        chunks,
        make_config(max_evidence_tokens=limit),
    )

    assert result.selected_chunks == chunks[:1]
    assert result.excluded_count == 1
    assert result.warnings


def test_skips_large_group_and_keeps_later_chunk():
    chunks = [
        make_chunk(" contenido" * 500),
        make_chunk("Evidencia breve"),
    ]

    limit = count_tokens(
        render_context(chunks[1:])
    )

    result = run_budget(
        chunks,
        make_config(max_evidence_tokens=limit),
    )

    assert result.selected_chunks == chunks[1:]


def test_table_group_preserved():
    chunks = [
        make_chunk("Parte 1", "table", element_id="T1", part=1),
        make_chunk("Narrativa"),
        make_chunk("Parte 2", "table", element_id="T1", part=2),
    ]

    result = run_budget(chunks)

    assert result.selected_chunks == chunks


def test_table_group_excluded_as_unit():
    chunks = [
        make_chunk("Parte breve", "table", element_id="T1", part=1),
        make_chunk("Narrativa"),
        make_chunk(" contenido" * 500, "table", element_id="T1", part=2),
    ]

    limit = count_tokens(
        render_context([chunks[1]])
    )

    result = run_budget(
        chunks,
        make_config(max_evidence_tokens=limit),
    )

    assert result.selected_chunks == [chunks[1]]
    assert result.excluded_count == 2


def test_no_group_fits():
    chunks = [
        make_chunk(" contenido" * 500)
    ]

    with pytest.raises(ContextBudgetError):
        run_budget(
            chunks,
            make_config(max_evidence_tokens=1),
        )


def test_prompt_exceeds_budget():
    with pytest.raises(ContextBudgetError):
        run_budget(
            [make_chunk("Evidencia")],
            make_config(max_prompt_tokens=1),
        )


def test_question_history_exceeds_budget():
    with pytest.raises(ContextBudgetError):
        run_budget(
            [make_chunk("Evidencia")],
            make_config(max_question_history_tokens=1),
        )


def test_empty_retrieval():
    result = run_budget([])

    assert result.selected_count == 0
    assert result.evidence_tokens == 0


def test_disabled_budget():
    chunks = [
        make_chunk(" contenido" * 500)
    ]

    result = run_budget(
        chunks,
        make_config(
            enabled=False,
            max_evidence_tokens=1,
        ),
    )

    assert result.selected_chunks == chunks
    assert result.warnings


def test_original_chunks_not_modified():
    chunks = [
        make_chunk("Narrativa"),
        make_chunk("Tabla", "table", element_id="T1"),
    ]

    original = deepcopy(chunks)

    run_budget(chunks)

    assert chunks == original


def test_token_accounting():
    result = run_budget(
        [make_chunk("Evidencia")]
    )

    assert result.estimated_input_tokens == (
        result.prompt_tokens
        + result.question_history_tokens
        + result.evidence_tokens
    )

    assert result.estimated_total_tokens == (
        result.estimated_input_tokens
        + result.reserved_output_tokens
        + result.safety_margin_tokens
    )

    assert (
        result.estimated_total_tokens
        <= result.max_total_tokens
    )

    assert result.count_is_estimated is True


def test_rendered_citations_counted():
    chunks = [
        make_chunk("Evidencia")
    ]

    result = run_budget(chunks)

    assert result.evidence_tokens == count_tokens(
        render_context(chunks)
    )

    assert result.evidence_tokens > count_tokens(
        chunks[0]["text"]
    )
