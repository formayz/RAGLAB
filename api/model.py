"""Adaptador pequeño, asíncrono y sin reintentos para OpenRouter."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from api.config import ModelSettings
from api.schemas import ChatRequest


def create_model(settings: ModelSettings) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=settings.api_base,
        api_key=settings.api_key,
        model=settings.model,
        temperature=0.5,
        timeout=30.0,
        max_retries=0,
    )


async def generate_answer(model: ChatOpenAI, request: ChatRequest) -> str:
    messages = []
    for turn in request.history:
        messages.append(HumanMessage(content=turn.user))
        messages.append(AIMessage(content=turn.assistant))
    messages.append(HumanMessage(content=request.question))
    response = await model.ainvoke(messages)
    content = response.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("El proveedor devolvió una respuesta vacía o no textual.")
    return content.strip()