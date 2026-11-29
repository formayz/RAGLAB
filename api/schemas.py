"""Esquemas y validación de las solicitudes HTTP."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


def validate_text(value: str) -> str:
    """Recorta texto y aplica los límites comunes a pregunta e historial."""
    if not isinstance(value, str):
        raise ValueError("debe ser texto.")
    value = value.strip()
    if not value:
        raise ValueError("no puede estar vacío.")
    if len(value) > 8000:
        raise ValueError("no puede superar 8000 caracteres después de recortar.")
    return value


class HistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    user: str
    assistant: str

    @field_validator("user", "assistant", mode="before")
    @classmethod
    def validate_turn_text(cls, value: object) -> str:
        return validate_text(value)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: str
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value: object) -> str:
        return validate_text(value)


class ChatResponse(BaseModel):
    answer: str
    sources: list[object] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail