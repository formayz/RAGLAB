"""Registro y enrutamiento explicito de bases MultiRAG."""

from dataclasses import dataclass
from typing import Awaitable, Callable

from api.schemas import RAGChatRequest
from api.rag_schemas_ppa import PPARAGResponse
from api.rag_wrapper import run_ppa_rag
from api.rag_sanidad import run_sanidad_rag


class UnknownKnowledgeBaseError(ValueError):
    """Base de conocimiento inexistente."""


class UnavailableKnowledgeBaseError(RuntimeError):
    """Base de conocimiento no habilitada."""


@dataclass(frozen=True)
class KnowledgeBase:
    id: str
    name: str
    description: str
    enabled: bool
    handler: Callable[
        [RAGChatRequest],
        Awaitable[PPARAGResponse]
    ]


class MultiRAGManager:
    """Selecciona exclusivamente la base solicitada."""

    def __init__(self, bases: list[KnowledgeBase]):
        self._bases = {}

        for base in bases:
            if not base.id or base.id != base.id.strip():
                raise ValueError("Identificador de base invalido.")

            if base.id in self._bases:
                raise ValueError(
                    f"Base duplicada: {base.id}"
                )

            if not callable(base.handler):
                raise ValueError(
                    f"Handler invalido: {base.id}"
                )

            self._bases[base.id] = base

    def list_bases(self) -> list[dict]:
        return [
            {
                "id": base.id,
                "name": base.name,
                "description": base.description,
                "enabled": base.enabled,
            }
            for base in self._bases.values()
        ]

    def get_base(self, base_id: str) -> KnowledgeBase:
        if base_id not in self._bases:
            raise UnknownKnowledgeBaseError(
                "La base seleccionada no existe."
            )

        base = self._bases[base_id]

        if not base.enabled:
            raise UnavailableKnowledgeBaseError(
                "La base seleccionada no esta habilitada."
            )

        return base

    async def query(
        self,
        base_id: str,
        request: RAGChatRequest,
    ) -> PPARAGResponse:

        base = self.get_base(base_id)

        if request.document_ids:
            raise ValueError(
                "El filtrado documental individual "
                "no esta implementado."
            )

        # Primera etapa: aislamiento conservador.
        # No se reutiliza historial de otras bases.
        isolated_request = RAGChatRequest(
            question=request.question,
            history=[],
            document_ids=[],
        )

        return await base.handler(isolated_request)


def create_multirag_manager() -> MultiRAGManager:

    return MultiRAGManager([
        KnowledgeBase(
            id="ppa",
            name="PPA - Epidemiologia",
            description=(
                "Evidencia cientifica sobre peste porcina "
                "africana y factores asociados."
            ),
            enabled=True,
            handler=run_ppa_rag,
        ),
        KnowledgeBase(
            id="ppa_sanidad",
            name="PPA - Sanidad Animal",
            description=(
                "Evidencia tecnica sobre etiologia, transmision, "
                "diagnostico, signos clinicos y prevencion de PPA. "
                "Fuente documental de junio de 2019."
            ),
            enabled=True,
            handler=run_sanidad_rag,
        ),
    ])


multirag_manager = create_multirag_manager()
