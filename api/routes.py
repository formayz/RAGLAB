"""Rutas HTTP y traducción segura de errores del proveedor."""

import asyncio
import logging

import httpx
from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from starlette.responses import JSONResponse

from api.config import load_model_settings
from api.model import create_model, generate_answer, generate_rag_answer
from api.rag_service import prepare_sources_and_context, retrieve_chunks, validate_citations
from api.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    RAGChatRequest,
    RAGChatResponse,
)

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def provider_error(exc: Exception) -> JSONResponse | None:
    """Mapea errores del proveedor sin exponer detalles sensibles."""
    if isinstance(exc, (AuthenticationError, RateLimitError, APIStatusError)):
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            return error_response(503, "provider_authentication_error", "El proveedor rechazó la autenticación.")
        if status == 429:
            return error_response(503, "provider_quota_error", "El proveedor indicó una cuota o límite excedido.")
        return error_response(503, "provider_unavailable", "El proveedor no pudo completar la solicitud.")
    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
        return error_response(504, "provider_timeout", "El proveedor excedió el tiempo máximo de espera.")
    if isinstance(exc, (APIConnectionError, httpx.ConnectError)):
        return error_response(502, "provider_connection_error", "No fue posible establecer conexión con el proveedor.")
    if isinstance(exc, ValueError):
        return error_response(502, "provider_invalid_response", "El proveedor devolvió una respuesta vacía o inválida.")
    return None


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "RAGLAB"}


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        422: {"model": ErrorResponse},  # FastAPI produce el formato uniforme mediante app.py
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def chat(payload: ChatRequest, request: Request):
    try:
        model = request.app.state.model
        if model is None:
            settings = load_model_settings()
            model = create_model(settings)
            request.app.state.model = model
        answer = await generate_answer(model, payload)
        return ChatResponse(answer=answer, sources=[])
    except RuntimeError:
        return error_response(503, "configuration_error", "Falta configurar OPENAI_API_KEY.")
    except Exception as exc:
        mapped = provider_error(exc)
        if mapped is not None:
            return mapped
        logger.error("Fallo interno al procesar la solicitud del proveedor.")
        return error_response(502, "provider_response_error", "No se pudo procesar la respuesta del proveedor.")


@router.post(
    "/rag/chat",
    response_model=RAGChatResponse,
    responses={
        422: {"model": ErrorResponse},
        501: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def rag_chat(payload: RAGChatRequest, request: Request):
    """Consulta RAG con recuperación local fuera del event loop."""
    if payload.document_ids:
        return error_response(
            501,
            "document_filter_not_implemented",
            "La selección de documentos todavía no está implementada.",
        )
    try:
        chunks = await run_in_threadpool(retrieve_chunks, payload.question)
        if not chunks or not any(chunk["text"].strip() for chunk in chunks):
            return RAGChatResponse(
                answer="No existe evidencia suficiente en los fragmentos recuperados.",
                abstained=True,
                sources_retrieved=[],
                sources_cited=[],
            )

        sources, context = prepare_sources_and_context(chunks)
        model = request.app.state.model
        if model is None:
            model = create_model(load_model_settings())
            request.app.state.model = model
        answer = await generate_rag_answer(model, payload, context)
        answer, cited, abstained = validate_citations(answer, sources)
        return RAGChatResponse(
            answer=answer,
            abstained=abstained,
            sources_retrieved=sources,
            sources_cited=cited,
        )
    except RuntimeError:
        return error_response(503, "configuration_error", "Falta configurar OPENAI_API_KEY.")
    except Exception as exc:
        mapped = provider_error(exc)
        if mapped is not None:
            return mapped
        logger.error("Fallo interno al procesar la solicitud RAG.", exc_info=True)
        return error_response(502, "rag_processing_error", "No se pudo procesar la consulta RAG.")