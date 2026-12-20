
"""Esquemas especializados de respuesta para el agente RAG PPA.

Extiende los contratos originales de RAGLAB sin modificarlos.
No realiza consultas a modelos ni modifica bases tensoriales.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from api.schemas import RAGSource, RAGChatResponse


PPAResponseStatus = Literal[
    "validated_with_limitations",
    "requires_review",
    "blocked",
    "abstained",
    "technical_error",
]


StructuralStatus = Literal[
    "structurally_valid",
    "invalid",
    "abstained",
    "not_evaluated",
]


NumericStatus = Literal[
    "numeric_matches_found",
    "no_numeric_claims",
    "requires_review",
    "not_evaluated",
]


NumericFindingStatus = Literal[
    "numeric_match",
    "numeric_not_found",
    "uncited_numeric_value",
    "operator_mismatch",
    "statistical_measure_mismatch",
    "confidence_interval_mismatch",
    "unit_mismatch",
    "effect_direction_mismatch",
    "statistical_context_unverified",
]


class PPASource(RAGSource):
    """Fuente documental con metadatos especializados."""

    section: str | None = None
    element_type: str | None = None
    chunk_id: str | None = None
    pages: list[int] = Field(default_factory=list)

    retrieval_method: Literal[
        "vector",
        "table_expansion",
        "inferential_retrieval",
    ] | None = None

    element_id: str | None = None

    table_part: int | None = Field(
        default=None,
        ge=1
    )

    table_parts: int | None = Field(
        default=None,
        ge=1
    )

    header_restored: bool = False

    expansion_anchor_id: str | None = None


class PPANumericFinding(BaseModel):
    """Resultado individual de la comprobación numérica."""

    model_config = ConfigDict(extra="forbid")

    claim: str
    value: str
    cited_ids: list[str] = Field(default_factory=list)
    matching_ids: list[str] = Field(default_factory=list)
    status: NumericFindingStatus


class PPAStructuralValidation(BaseModel):
    """Resultado de los controles estructurales."""

    status: StructuralStatus = "not_evaluated"
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PPANumericValidation(BaseModel):
    """Resultado de la revisión preliminar de cifras."""

    status: NumericStatus = "not_evaluated"

    findings: list[PPANumericFinding] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(default_factory=list)


class PPASemanticValidation(BaseModel):
    """Estado de la validación semántica.

    La verificación semántica avanzada permanece pendiente.
    """

    enabled: bool = False
    verified: bool = False

    status: Literal[
        "disabled",
        "not_evaluated",
    ] = "disabled"

    model_name: str | None = None

    warnings: list[str] = Field(
        default_factory=lambda: [
            "La correspondencia semántica y científica "
            "de las afirmaciones no ha sido verificada."
        ]
    )


class PPACitationRepair(BaseModel):
    """Registro auditable de la reparación formal de citas."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "not_evaluated",
        "not_required",
        "repaired",
        "blocked",
    ] = "not_evaluated"

    repaired: bool = False

    actions: list[str] = Field(default_factory=list)

    errors: list[str] = Field(default_factory=list)

    warnings: list[str] = Field(default_factory=list)

    body_ids: list[str] = Field(default_factory=list)

    declared_ids: list[str] = Field(default_factory=list)

    final_ids: list[str] = Field(default_factory=list)

    semantic_verified: Literal[False] = False



class PPAValidationReport(BaseModel):
    """Consolidación de los controles de validación."""

    citation_repair: PPACitationRepair = Field(
        default_factory=PPACitationRepair
    )
    structural: PPAStructuralValidation = Field(
        default_factory=PPAStructuralValidation
    )

    numeric: PPANumericValidation = Field(
        default_factory=PPANumericValidation
    )

    semantic: PPASemanticValidation = Field(
        default_factory=PPASemanticValidation
    )


class PPAAgentInfo(BaseModel):
    """Identificación y trazabilidad del agente."""

    id: str = "ppa"

    name: str = (
        "Agente especializado en Peste Porcina Africana"
    )

    version: str = "1.0.0"
    language: str = "es"
    human_decision_required: bool = True


class PPAModelInfo(BaseModel):
    """Identificación de los modelos utilizados."""

    provider: str = "OpenRouter"
    requested_model: str | None = None
    actual_model: str | None = None
    embedding_model: str | None = None


class PPARAGResponse(RAGChatResponse):
    """Respuesta integral del agente especializado PPA."""

    status: PPAResponseStatus

    sources_retrieved: list[PPASource] = Field(
        default_factory=list
    )

    sources_cited: list[PPASource] = Field(
        default_factory=list
    )

    agent: PPAAgentInfo = Field(
        default_factory=PPAAgentInfo
    )

    model: PPAModelInfo = Field(
        default_factory=PPAModelInfo
    )

    validation: PPAValidationReport = Field(
        default_factory=PPAValidationReport
    )

    warnings: list[str] = Field(default_factory=list)

    semantic_verified: bool = False

    human_review_required: bool = True

    error_code: str | None = None
