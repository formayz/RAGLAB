"""Endpoints independientes para la arquitectura MultiRAG."""

import logging

from fastapi import APIRouter
from starlette.responses import JSONResponse

from api.schemas import RAGChatRequest
from api.rag_schemas_ppa import PPARAGResponse
from api.rag_manager import (
    multirag_manager,
    UnknownKnowledgeBaseError,
    UnavailableKnowledgeBaseError,
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag")


def error_response(status_code, code, message):
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
            }
        },
    )


@router.get("/bases")
async def list_knowledge_bases():
    """Expone el catalogo de bases registradas."""

    return {
        "bases": multirag_manager.list_bases()
    }


@router.post(
    "/bases/{base_id}/chat",
    response_model=PPARAGResponse,
)
async def query_knowledge_base(
    base_id: str,
    request: RAGChatRequest,
):
    """Consulta exclusivamente la base seleccionada."""

    try:
        multirag_manager.get_base(base_id)

        if request.document_ids:
            return error_response(
                501,
                "document_filter_not_implemented",
                "El filtrado documental individual "
                "todavia no esta implementado.",
            )

        return await multirag_manager.query(
            base_id,
            request,
        )

    except UnknownKnowledgeBaseError:
        return error_response(
            404,
            "knowledge_base_not_found",
            "La base seleccionada no existe.",
        )

    except UnavailableKnowledgeBaseError:
        return error_response(
            503,
            "knowledge_base_unavailable",
            "La base seleccionada no esta habilitada.",
        )

    except Exception as exc:
        logger.error(
            "Error MultiRAG: %s",
            type(exc).__name__,
        )

        return error_response(
            500,
            "multirag_internal_error",
            "No fue posible completar la consulta.",
        )
