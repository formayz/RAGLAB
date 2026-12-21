"""Aplicación ASGI de RAGLAB, segura de importar sin clave ni consola."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from api.routes import router
from api.multirag_routes import router as multirag_router

app = FastAPI(title="RAGLAB API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    detail = errors[0].get("msg", "Solicitud inválida.") if errors else "Solicitud inválida."
    return JSONResponse(status_code=422, content={"error": {"code": "validation_error", "message": detail}})


app.state.model = None
app.include_router(router)
app.include_router(multirag_router)