"""Rutas HTTP y traducción segura de errores del proveedor."""

import asyncio
import logging

import httpx
from fastapi import APIRouter, Request
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from starlette.responses import JSONResponse

from api.config import load_model_settings
from api.model import create_model, generate_answer
from api.schemas import ChatRequest, ChatResponse, ErrorResponse

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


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
    except (AuthenticationError, RateLimitError, APIStatusError) as exc:
        status = getattr(exc, "status_code", None)
        if status == 401 or status == 403:
            return error_response(503, "provider_authentication_error", "El proveedor rechazó la autenticación.")
        if status == 429:
            return error_response(503, "provider_quota_error", "El proveedor indicó una cuota o límite excedido.")
        return error_response(503, "provider_unavailable", "El proveedor no pudo completar la solicitud.")
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return error_response(504, "provider_timeout", "El proveedor excedió el tiempo máximo de espera.")
    except (APIConnectionError, httpx.ConnectError):
        return error_response(502, "provider_connection_error", "No fue posible establecer conexión con el proveedor.")
    except ValueError:
        return error_response(502, "provider_invalid_response", "El proveedor devolvió una respuesta vacía o inválida.")
    except Exception:
        logger.error("Fallo interno al procesar la solicitud del proveedor.")
        return error_response(502, "provider_response_error", "No se pudo procesar la respuesta del proveedor.")