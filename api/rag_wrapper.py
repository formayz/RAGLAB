
"""Orquestador integral del agente especializado RAG PPA.

Integra recuperación documental, generación mediante LLM,
validación estructural, revisión numérica y trazabilidad.

No modifica las bases tensoriales ni los componentes
originales de RAGLAB.
"""

import asyncio
import logging

from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from api.config import ModelSettings, load_model_settings
from api.rag_generation_config import (
    create_ppa_model,
    validate_generation_config,
)
from api.schemas import RAGChatRequest

from api.rag_retriever_ppa import (
    load_ppa_config,
    retrieve_ppa_chunks,
)

from api.rag_service import prepare_sources_and_context

from api.rag_context_budget import (
    apply_context_budget,
    validate_budget_config,
)

from api.rag_validator import (
    ABSTENTION_MESSAGE,
    validate_structure,
)

from api.rag_evidence_validator import (
    validate_numeric_evidence,
)
from api.rag_citation_repair import (
    repair_citations,
)
from api.rag_schemas_ppa import (
    PPAAgentInfo,
    PPAModelInfo,
    PPASource,
    PPACitationRepair,
    PPAStructuralValidation,
    PPANumericValidation,
    PPASemanticValidation,
    PPAValidationReport,
    PPARAGResponse,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger(__name__)


def load_operational_prompt(
    config: dict[str, Any],
) -> str:
    """Carga el prompt operativo especializado PPA."""

    prompt_config = config["prompts"]

    if not prompt_config.get("use_operational_prompt"):
        raise ValueError(
            "El prompt operativo PPA debe estar habilitado."
        )

    prompt_path = (
        PROJECT_ROOT / prompt_config["operational_path"]
    )

    prompt = prompt_path.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not prompt:
        raise ValueError(
            "El prompt operativo PPA está vacío."
        )

    return prompt


def prepare_ppa_sources(
    chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Amplía las fuentes conservando los IDs originales."""

    sources, context = prepare_sources_and_context(
        chunks
    )

    if len(sources) != len(chunks):
        raise ValueError(
            "Inconsistencia entre fuentes y fragmentos."
        )

    enriched_sources = []

    for index, (source, chunk) in enumerate(
        zip(sources, chunks),
        start=1,
    ):

        if source["id"] != f"F{index}":
            raise ValueError(
                "La secuencia de identificadores no coincide."
            )

        metadata = chunk.get("metadata", {})

        enriched = {
            **source,
            "section": metadata.get("section"),
            "element_type": metadata.get("element_type"),
            "chunk_id": (
                str(metadata["id"])
                if metadata.get("id") is not None
                else None
            ),
            "pages": metadata.get("pages") or [],
            "retrieval_method": metadata.get(
                "retrieval_method"
            ),
            "element_id": metadata.get("element_id"),
            "table_part": metadata.get("table_part"),
            "table_parts": metadata.get("table_parts"),
            "header_restored": metadata.get(
                "header_restored", False
            ),
            "expansion_anchor_id": metadata.get(
                "expansion_anchor_id"
            ),
        }

        validated_source = PPASource(**enriched)

        enriched_sources.append(
            validated_source.model_dump()
        )

    return enriched_sources, context


def build_ppa_system_prompt(prompt: str) -> str:
    return (
        prompt
        + "\n\nREGLA DE CONTEXTO CONVERSACIONAL:\n"
        "El historial sirve únicamente para comprender "
        "la conversación. No constituye evidencia "
        "científica ni autoriza reutilizar citas "
        "de respuestas anteriores. Utiliza únicamente "
        "las fuentes recuperadas en esta solicitud."
    )


EVIDENCE_PREFIX = "FRAGMENTOS DOCUMENTALES RECUPERADOS:\n"
QUESTION_PREFIX = "\n\nPREGUNTA ACTUAL DEL USUARIO:\n"


def build_question_history(request: RAGChatRequest) -> str:
    parts = []

    for turn in request.history:
        parts.extend([turn.user, turn.assistant])

    parts.append(EVIDENCE_PREFIX)
    parts.append(QUESTION_PREFIX)
    parts.append(request.question)

    return "\n".join(parts)


async def generate_ppa_answer(
    model: Any,
    request: RAGChatRequest,
    prompt: str,
    context: str,
) -> tuple[str, str | None]:
    """Genera una respuesta usando el prompt especializado."""

    messages = [
        SystemMessage(
            content=build_ppa_system_prompt(prompt)
        )
    ]

    for turn in request.history:
        messages.append(
            HumanMessage(content=turn.user)
        )
        messages.append(
            AIMessage(content=turn.assistant)
        )

    messages.append(
        HumanMessage(
            content=(
                EVIDENCE_PREFIX
                + context
                + QUESTION_PREFIX
                + request.question
            )
        )
    )

    try:
        response = await model.ainvoke(messages)
    except Exception as exc:
        logger.error(
            "Diagnostico PPA: PROVIDER_INVOCATION_ERROR; "
            "exception_type=%s",
            type(exc).__name__,
        )
        raise

    metadata = (
        getattr(response, "response_metadata", {}) or {}
    )

    finish_reason = metadata.get("finish_reason")

    diagnostic_model = (
        metadata.get("model_name")
        or metadata.get("model")
    )

    usage = getattr(response, "usage_metadata", None)
    usage = usage if isinstance(usage, dict) else {}

    provider_usage = metadata.get("token_usage")
    provider_usage = (
        provider_usage
        if isinstance(provider_usage, dict)
        else {}
    )

    output_details = usage.get("output_token_details")
    output_details = (
        output_details
        if isinstance(output_details, dict)
        else {}
    )

    completion_details = provider_usage.get(
        "completion_tokens_details"
    )
    completion_details = (
        completion_details
        if isinstance(completion_details, dict)
        else {}
    )

    input_tokens = usage.get(
        "input_tokens",
        provider_usage.get("prompt_tokens"),
    )

    output_tokens = usage.get(
        "output_tokens",
        provider_usage.get("completion_tokens"),
    )

    reasoning_tokens = output_details.get(
        "reasoning",
        completion_details.get("reasoning_tokens"),
    )

    diagnostic_content = getattr(response, "content", None)

    visible_chars = (
        len(diagnostic_content)
        if isinstance(diagnostic_content, str)
        else None
    )

    if finish_reason in (
        "length",
        "max_tokens",
        "max_output_tokens",
    ):
        logger.error(
            "Diagnostico PPA: OUTPUT_TRUNCATED; "
            "finish_reason=%s; model=%s; "
            "input_tokens=%s; output_tokens=%s; "
            "reasoning_tokens=%s; visible_chars=%s",
            finish_reason,
            diagnostic_model,
            input_tokens,
            output_tokens,
            reasoning_tokens,
            visible_chars,
        )
        raise ValueError(
            "Respuesta truncada por el limite de generacion."
        )

    content = response.content

    if not isinstance(content, str) or not content.strip():
        logger.error(
            "Diagnostico PPA: INVALID_OUTPUT; "
            "content_type=%s; empty_text=%s",
            type(content).__name__,
            isinstance(content, str) and not content.strip(),
        )
        raise ValueError(
            "El proveedor devolvio una respuesta vacia o no textual."
        )

    actual_model = (
        metadata.get("model_name")
        or metadata.get("model")
    )

    return (
        content.strip(),
        str(actual_model) if actual_model else None,
    )


async def run_ppa_rag(
    request: RAGChatRequest,
    model: Any = None,
    *,
    config_loader: Any = None,
    retrieve_chunks: Any = None,
) -> PPARAGResponse:
    """Ejecuta el flujo integral del agente especializado."""

    agent_info = PPAAgentInfo()
    model_info = PPAModelInfo()
    validation = PPAValidationReport()

    sources = []
    warnings = []
    stage = "configuration"

    try:

        config = (
            load_ppa_config()
            if config_loader is None
            else config_loader()
        )

        budget_config = config["context_budget"]
        validate_budget_config(budget_config)

        generation_config = config["generation"]
        validate_generation_config(generation_config)

        agent_info = PPAAgentInfo(
            **config["agent"]
        )

        model_info.embedding_model = (
            config["embedding"]["model_name"]
        )

        semantic_config = (
            config["validation"]["semantic"]
        )

        if semantic_config.get("enabled"):
            raise ValueError(
                "La validación semántica avanzada "
                "todavía no está implementada."
            )

        validation.semantic = PPASemanticValidation(
            enabled=False,
            verified=False,
            status="disabled",
        )

        if request.document_ids:

            return PPARAGResponse(
                answer=(
                    "El filtrado por documentos individuales "
                    "todavía no está implementado para "
                    "el agente PPA."
                ),
                abstained=False,
                status="technical_error",
                agent=agent_info,
                model=model_info,
                validation=validation,
                error_code="document_filter_not_implemented",
            )

        stage = "prompt"

        prompt = load_operational_prompt(config)

        stage = "retrieval"

        chunks = await asyncio.to_thread(
            retrieve_ppa_chunks
            if retrieve_chunks is None
            else retrieve_chunks,
            request.question,
        )

        if not chunks:

            return PPARAGResponse(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                status="abstained",
                agent=agent_info,
                model=model_info,
                validation=validation,
                warnings=[
                    "No se recuperaron fragmentos "
                    "documentales para esta consulta."
                ],
            )

        stage = "context_budget"

        budget_result = apply_context_budget(
            chunks=chunks,
            prompt=build_ppa_system_prompt(prompt),
            question_history=build_question_history(request),
            config=budget_config,
            render_context=lambda items: prepare_ppa_sources(items)[1],
        )

        chunks = budget_result.selected_chunks

        warnings.extend(budget_result.warnings)

        warnings.append(
            "Presupuesto estimado de contexto: "
            f"recuperados={budget_result.retrieved_count}; "
            f"seleccionados={budget_result.selected_count}; "
            f"excluidos={budget_result.excluded_count}; "
            f"prompt={budget_result.prompt_tokens}; "
            f"pregunta_historial={budget_result.question_history_tokens}; "
            f"evidencia={budget_result.evidence_tokens}; "
            f"entrada={budget_result.estimated_input_tokens}; "
            f"reserva_salida={budget_result.reserved_output_tokens}; "
            f"margen={budget_result.safety_margin_tokens}; "
            f"total={budget_result.estimated_total_tokens}; "
            f"limite={budget_result.max_total_tokens}."
        )

        stage = "source_preparation"

        sources, context = prepare_ppa_sources(
            chunks
        )

        stage = "model_initialization"

        if model is None:

            base_settings = load_model_settings()

            settings = ModelSettings(
                api_key=base_settings.api_key,
                api_base=base_settings.api_base,
                model=generation_config["model_name"],
            )

            model_info.requested_model = settings.model

            model = create_ppa_model(
                settings,
                generation_config,
            )

        else:

            requested_model = getattr(
                model,
                "model_name",
                None,
            )

            if isinstance(requested_model, str):
                model_info.requested_model = (
                    requested_model
                )

        stage = "model_binding"

        if budget_config["enabled"]:
            model = model.bind(
                max_tokens=budget_config["reserved_output_tokens"]
            )

        stage = "generation"

        raw_answer, actual_model = (
            await generate_ppa_answer(
                model,
                request,
                prompt,
                context,
            )
        )

        model_info.actual_model = actual_model


        stage = "citation_repair"

        repair = repair_citations(
            raw_answer,
            sources,
        )

        validation.citation_repair = PPACitationRepair(
            status=repair.status,
            repaired=repair.repaired,
            actions=repair.actions,
            errors=repair.errors,
            warnings=repair.warnings,
            body_ids=repair.body_ids,
            declared_ids=repair.declared_ids,
            final_ids=repair.final_ids,
            semantic_verified=False,
        )

        warnings.extend(repair.warnings)

        if repair.status == "blocked":

            return PPARAGResponse(
                answer=(
                    "La respuesta generada fue bloqueada "
                    "porque no superó los controles "
                    "formales de citación."
                ),
                abstained=False,
                status="blocked",
                sources_retrieved=sources,
                sources_cited=[],
                agent=agent_info,
                model=model_info,
                validation=validation,
                warnings=list(dict.fromkeys(warnings)),
                error_code="invalid_response_structure",
                semantic_verified=False,
                human_review_required=True,
            )

        stage = "structural_validation"

        structural = validate_structure(
            repair.answer,
            sources,
        )


        validation.structural = (
            PPAStructuralValidation(
                status=structural.status,
                errors=structural.errors,
                warnings=structural.warnings,
            )
        )

        warnings.extend(structural.warnings)

        if structural.status == "invalid":

            return PPARAGResponse(
                answer=(
                    "La respuesta generada fue bloqueada "
                    "porque no superó los controles "
                    "estructurales de citación."
                ),
                abstained=False,
                status="blocked",
                sources_retrieved=sources,
                sources_cited=[],
                agent=agent_info,
                model=model_info,
                validation=validation,
                warnings=warnings,
                error_code="invalid_response_structure",
            )

        if structural.abstained:

            return PPARAGResponse(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                status="abstained",
                sources_retrieved=sources,
                sources_cited=[],
                agent=agent_info,
                model=model_info,
                validation=validation,
                warnings=warnings,
            )

        stage = "numeric_validation"

        numeric = validate_numeric_evidence(
            structural.answer,
            chunks,
        )

        validation.numeric = PPANumericValidation(
            status=numeric.status,
            findings=[
                asdict(finding)
                for finding in numeric.findings
            ],
            warnings=numeric.warnings,
        )

        warnings.extend(numeric.warnings)

        warnings.extend(
            validation.semantic.warnings
        )

        requires_review = (
            budget_result.excluded_count > 0
            or not budget_config["enabled"]
            or repair.repaired
            or numeric.status == "requires_review"
            or any(
                "listado final de fuentes" in warning
                or "abstención parcial" in warning
                for warning in structural.warnings
            )
        )

        status = (
            "requires_review"
            if requires_review
            else "validated_with_limitations"
        )

        if requires_review:

            warnings.append(
                "La respuesta contiene elementos "
                "que requieren revisión humana antes "
                "de utilizarse como evidencia científica."
            )

        stage = "response"

        return PPARAGResponse(
            answer=structural.answer,
            abstained=False,
            status=status,
            sources_retrieved=sources,
            sources_cited=structural.sources_cited,
            agent=agent_info,
            model=model_info,
            validation=validation,
            warnings=list(dict.fromkeys(warnings)),
            semantic_verified=False,
            human_review_required=True,
        )

    except Exception as exc:

        logger.error(
            "Error del agente PPA en etapa %s (%s)",
            stage,
            type(exc).__name__,
        )

        return PPARAGResponse(
            answer=(
                "No fue posible completar la consulta "
                "debido a un error técnico del agente PPA."
            ),
            abstained=False,
            status="technical_error",
            sources_retrieved=sources,
            sources_cited=[],
            agent=agent_info,
            model=model_info,
            validation=validation,
            warnings=list(dict.fromkeys(
                warnings + [f"Etapa afectada: {stage}."]
            )),
            error_code=f"ppa_{stage}_error",
            semantic_verified=False,
            human_review_required=True,
        )

