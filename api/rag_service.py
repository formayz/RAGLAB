"""Recuperación compartida y preparación de fuentes para los clientes RAG."""

import json
import re
import threading
from pathlib import Path
from typing import Any

import deeplake
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_retriever = None
_retriever_lock = threading.Lock()


def load_rag_config() -> dict[str, Any]:
    """Carga config.json sin leer ni inicializar credenciales del proveedor."""
    with (PROJECT_ROOT / "config.json").open(encoding="utf-8") as config_file:
        return json.load(config_file)


class RagRetriever:
    """Modelo y dataset de solo lectura compartidos para recuperación local."""

    def __init__(self, config: dict[str, Any]):
        dl_cfg = config["deeplake"]
        emb_cfg = config["embedding"]
        dataset_path = Path(dl_cfg["dataset_path"]).expanduser()
        if not dataset_path.is_absolute():
            dataset_path = PROJECT_ROOT / dataset_path
        if not dataset_path.is_dir():
            raise FileNotFoundError(f"No se encontró la base Deep Lake en: {dataset_path}")

        self.k = int(config.get("retrieval", {}).get("k", 10))
        if self.k <= 0:
            raise ValueError("retrieval.k debe ser mayor que cero")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=emb_cfg["model_name"],
            model_kwargs={"device": emb_cfg.get("device", "cpu")},
            encode_kwargs={
                "normalize_embeddings": bool(emb_cfg.get("normalize_embeddings", True))
            },
        )
        self.dataset = deeplake.load(
            str(dataset_path.resolve()),
            read_only=True,
            verbose=False,
        )
        self.dataset.checkout("main")
        required = {"embedding", "text", "metadata"}
        missing = required.difference(self.dataset.tensors)
        if missing:
            raise ValueError(f"La base Deep Lake no contiene tensores requeridos: {sorted(missing)}")
        self._lock = threading.Lock()

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """Devuelve hasta k fragmentos, su coseno y los metadatos de Deep Lake."""
        with self._lock:
            query_vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
            document_vectors = np.asarray(self.dataset["embedding"].numpy(), dtype=np.float32)
            query_norm = np.linalg.norm(query_vector)
            document_norms = np.linalg.norm(document_vectors, axis=1)
            scores = (document_vectors @ query_vector) / (document_norms * query_norm + 1e-12)
            indices = np.argsort(scores)[::-1][: min(self.k, len(scores))]
            texts = self.dataset["text"].data(aslist=True)["value"]
            metadata = self.dataset["metadata"].data(aslist=True)["value"]

        results = []
        for index in indices:
            index = int(index)
            raw_metadata = metadata[index]
            results.append({
                "text": str(texts[index]),
                "score": float(scores[index]),
                "metadata": raw_metadata if isinstance(raw_metadata, dict) else {},
            })
        return results


def get_retriever() -> RagRetriever:
    """Inicializa una sola instancia bajo demanda; seguro ante primer acceso concurrente."""
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = RagRetriever(load_rag_config())
    return _retriever


def retrieve_chunks(query: str) -> list[dict[str, Any]]:
    """Punto de entrada común para API y aplicación de consola."""
    return get_retriever().retrieve(query)


def prepare_sources_and_context(
    chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Asigna IDs estables por respuesta y arma contexto con procedencia real."""
    sources = []
    context = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]
        source_path = metadata.get("source")
        page_label = metadata.get("page_label")
        if page_label not in (None, ""):
            page = str(page_label)
        elif metadata.get("page") is not None:
            page = str(int(metadata["page"]) + 1)
        else:
            page = "no disponible"
        source = {
            "id": f"F{index}",
            "document": Path(str(source_path)).name if source_path else "no disponible",
            "page": page,
            "similarity": float(chunk["score"]),
        }
        sources.append(source)
        context.append(
            f"[{source['id']}] Documento: {source['document']}; página: {page}; "
            f"similitud del coseno: {source['similarity']:.4f}.\n{chunk['text']}"
        )
    return sources, "\n\n".join(context)


def validate_citations(answer: str, sources: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]], bool]:
    """Neutraliza IDs inexistentes y determina abstención sin umbral de coseno."""
    known = {source["id"] for source in sources}
    cited_ids = set(re.findall(r"\[(F\d+)\]", answer))
    valid_ids = cited_ids & known
    invalid_ids = cited_ids - known
    for invalid_id in invalid_ids:
        answer = answer.replace(f"[{invalid_id}]", "[referencia no válida]")
    abstained = "no existe evidencia suficiente en los fragmentos recuperados" in answer.casefold()
    if invalid_ids or (not abstained and not valid_ids):
        answer = "No existe evidencia suficiente en los fragmentos recuperados."
        abstained = True
        valid_ids.clear()
    elif abstained:
        answer = "No existe evidencia suficiente en los fragmentos recuperados."
        valid_ids.clear()
    cited = [source for source in sources if source["id"] in valid_ids]
    return answer, cited, abstained