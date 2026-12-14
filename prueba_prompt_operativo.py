import asyncio
import deeplake
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_core.messages import SystemMessage, HumanMessage
from api.config import load_model_settings
from api.model import create_model
from api.rag_service import prepare_sources_and_context, validate_citations

# 1. Cargar el prompt operativo

prompt = Path(
    "prompts/prompt_operativo_ppa.md"
).read_text(encoding="utf-8-sig")

print("PROMPT OPERATIVO CARGADO:", len(prompt), "caracteres")

# 2. Cargar la base tensorial en modo lectura

ds = deeplake.load(
    "deeplake_db/ppa_docling",
    read_only=True
)

rows = [
    {
        "text": ds["text"][i].data()["value"],
        "metadata": ds["metadata"][i].data()["value"]
    }
    for i in range(len(ds))
]

# 3. Excluir referencias bibliograficas de esta prueba

rows = [
    x for x in rows
    if x["metadata"].get(
        "section", ""
    ).strip().casefold() != "references"
]

# 4. Cargar el modelo multilingue

e = SentenceTransformer(
    "intfloat/multilingual-e5-base",
    device="cpu",
    local_files_only=True
)

v = e.encode(
    ["passage: " + x["text"] for x in rows],
    normalize_embeddings=True,
    batch_size=8,
    show_progress_bar=True
)

# 5. Pregunta de diagnostico

q = (
    "Que caracteristicas demograficas de los productores "
    "porcinos estuvieron asociadas con un mayor numero "
    "de animales seropositivos o positivos al virus "
    "de la PPA en Cerdena, segun el estudio?"
)

# 6. Recuperacion mediante similitud del coseno

scores = v @ e.encode(
    "query: " + q,
    normalize_embeddings=True
)

ranking = np.argsort(-scores)

chunks = [
    dict(rows[i], score=float(scores[i]))
    for i in ranking[:10]
]

sources, context = prepare_sources_and_context(chunks)

print("\nPREGUNTA:", q)
print("\nTOTAL RECUPERADOS:", len(chunks))
print("\nCONTEXTO RECUPERADO:", context)

# 7. Generacion con el nuevo prompt operativo

async def main():

    llm = create_model(load_model_settings())

    response = await llm.ainvoke([
        SystemMessage(content=prompt),
        HumanMessage(
            content=(
                f"Fragmentos recuperados:\n{context}"
                f"\n\nPregunta:\n{q}"
            )
        )
    ])

    answer = response.content

    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("El LLM no devolvio una respuesta textual valida.")

    # 8. Validacion de citas

    result, cited, abstained = validate_citations(
        answer,
        sources
    )

    print("\nRESPUESTA ORIGINAL:", answer)
    print("\nRESPUESTA VALIDADA:", result)
    print("\nFUENTES CITADAS:", cited)
    print("\nABSTENCION:", abstained)
    print("\nMETADATOS LLM:", response.response_metadata)


if __name__ == "__main__":
    asyncio.run(main())
