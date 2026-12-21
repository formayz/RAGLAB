import json
from pathlib import Path
from threading import Lock

from api.rag_retriever_ppa import PPACorpusRetriever
from api.rag_wrapper import run_ppa_rag
from api.schemas import RAGChatRequest
from api.rag_schemas_ppa import PPARAGResponse

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "config_ppa_sanidad.json"

DATASET_PATH = (
    ROOT / "deeplake_db" / "ppa_sanidad_e5_contextual"
)

_retriever = None
_retriever_lock = Lock()


def load_sanidad_config() -> dict:

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8-sig")
    )

    if config["agent"]["id"] != "ppa_sanidad":
        raise ValueError("Identificador de agente incorrecto.")

    configured_path = (
        ROOT / config["deeplake"]["dataset_path"]
    ).resolve()

    if configured_path != DATASET_PATH.resolve():
        raise ValueError("Base vectorial incorrecta.")

    if not configured_path.is_dir():
        raise FileNotFoundError("Base Sanidad Animal no disponible.")

    if config["deeplake"]["read_only"] is not True:
        raise ValueError("La base debe abrirse en solo lectura.")

    if config["deeplake"]["overwrite"] is not False:
        raise ValueError("No se permite sobrescribir la base.")

    if config["retrieval"]["table_expansion"]["enabled"]:
        raise ValueError("Expansion tabular no permitida.")

    if config["retrieval"]["inferential_retrieval"]["enabled"]:
        raise ValueError("Recuperacion inferencial no permitida.")

    if config["generation"]["free_only"] is not True:
        raise ValueError("Solo se permite generacion gratuita.")

    config["deeplake"]["dataset_path"] = str(configured_path)

    return config


def get_sanidad_retriever() -> PPACorpusRetriever:

    global _retriever

    if _retriever is None:

        with _retriever_lock:

            if _retriever is None:

                candidate = PPACorpusRetriever(
                    load_sanidad_config()
                )

                if not candidate.metadata:
                    raise ValueError("Base documental vacia.")

                for metadata in candidate.metadata:

                    if (
                        metadata.get("knowledge_base_id")
                        != "ppa_sanidad"
                    ):
                        raise ValueError(
                            "Fragmento de otra base detectado."
                        )

                    if metadata.get("document") != "PPATEXTO.pdf":
                        raise ValueError(
                            "Documento no autorizado."
                        )

                    if (
                        metadata.get("embedding_strategy")
                        != "document_title_section_text"
                    ):
                        raise ValueError(
                            "Estrategia de indexacion incorrecta."
                        )

                _retriever = candidate

    return _retriever


def retrieve_sanidad_chunks(
    query: str,
    k: int | None = None,
) -> list[dict]:

    chunks = get_sanidad_retriever().retrieve(
        query,
        k=k
    )

    for chunk in chunks:

        metadata = chunk["metadata"]

        if metadata.get("knowledge_base_id") != "ppa_sanidad":
            raise ValueError("Violacion de aislamiento documental.")

        if metadata.get("document") != "PPATEXTO.pdf":
            raise ValueError("Documento no autorizado.")

    return chunks


async def run_sanidad_rag(
    request: RAGChatRequest,
    model=None,
) -> PPARAGResponse:

    return await run_ppa_rag(
        request,
        model=model,
        config_loader=load_sanidad_config,
        retrieve_chunks=retrieve_sanidad_chunks,
    )
