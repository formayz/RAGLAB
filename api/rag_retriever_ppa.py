
"""Recuperador documental especializado para el agente PPA."""

import json
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import deeplake
import numpy as np
from sentence_transformers import SentenceTransformer

from api.rag_table_expansion import (
    expand_table_context,
    validate_expansion_config,
)

from api.rag_inferential_retrieval import (
    supplement_inferential_context,
    validate_inferential_config,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config_ppa.json"

_retriever = None
_retriever_lock = threading.Lock()

_shared_models = {}
_shared_models_lock = threading.Lock()


def get_shared_embedding_model(
    model_name: str,
    device: str,
    local_files_only: bool,
    dimension: int,
):
    """Comparte modelos compatibles dentro del proceso."""

    key = (
        model_name,
        device,
        local_files_only,
        dimension,
    )

    with _shared_models_lock:

        if key not in _shared_models:

            model = SentenceTransformer(
                model_name,
                device=device,
                local_files_only=local_files_only,
            )

            if model.get_sentence_embedding_dimension() != dimension:
                raise ValueError(
                    "El modelo cargado no coincide con "
                    "la dimension configurada."
                )

            _shared_models[key] = (
                model,
                threading.Lock(),
            )

        return _shared_models[key]


def load_ppa_config() -> dict[str, Any]:
    """Carga la configuracion especializada del agente PPA."""

    with CONFIG_PATH.open(encoding="utf-8-sig") as file:
        return json.load(file)


class PPACorpusRetriever:
    """Recuperacion multilingue sobre una base tensorial de solo lectura."""

    def __init__(self, config: dict[str, Any]):

        self.config = config

        emb_cfg = config["embedding"]
        dl_cfg = config["deeplake"]
        ret_cfg = config["retrieval"]

        self.table_expansion_config = validate_expansion_config(
            ret_cfg.get("table_expansion")
        )

        self.inferential_retrieval_config = validate_inferential_config(
            ret_cfg.get("inferential_retrieval")
        )

        self.model_name = emb_cfg["model_name"]
        self.dimension = int(emb_cfg["dimension"])
        self.query_prefix = emb_cfg["query_prefix"]
        self.passage_prefix = emb_cfg["passage_prefix"]

        self.normalize = bool(
            emb_cfg.get("normalize_embeddings", True)
        )

        self.k = int(ret_cfg.get("k", 10))

        if self.k <= 0:
            raise ValueError("Top-k debe ser mayor que cero.")

        if ret_cfg.get("similarity_metric") != "cosine":
            raise ValueError("Metrica de similitud no compatible.")

        self.minimum_similarity = ret_cfg.get(
            "minimum_similarity"
        )

        if self.minimum_similarity is not None:
            self.minimum_similarity = float(
                self.minimum_similarity
            )

            if not -1.0 <= self.minimum_similarity <= 1.0:
                raise ValueError(
                    "Umbral de similitud fuera del rango permitido."
                )

        self.exclude_references = bool(
            ret_cfg.get("exclude_references", False)
        )

        self.excluded_sections = {
            str(section).strip().casefold()
            for section in ret_cfg.get("excluded_sections", [])
        }

        if dl_cfg.get("read_only") is not True:
            raise ValueError(
                "La base PPA debe abrirse en modo de solo lectura."
            )

        if dl_cfg.get("overwrite") is not False:
            raise ValueError(
                "La sobrescritura de la base PPA debe estar desactivada."
            )

        dataset_path = Path(
            dl_cfg["dataset_path"]
        ).expanduser()

        if not dataset_path.is_absolute():
            dataset_path = PROJECT_ROOT / dataset_path

        if not dataset_path.is_dir():
            raise FileNotFoundError(
                f"No se encontro la base tensorial: {dataset_path}"
            )

        self.dataset_path = dataset_path.resolve()

        self.dataset = deeplake.load(
            str(self.dataset_path),
            read_only=True,
            verbose=False
        )

        required = {"embedding", "text", "metadata"}

        missing = required.difference(
            self.dataset.tensors
        )

        if missing:
            raise ValueError(
                f"Tensores faltantes: {sorted(missing)}"
            )

        if len(self.dataset) == 0:
            raise ValueError("La base tensorial esta vacia.")

        self.vectors = np.asarray(
            self.dataset["embedding"].numpy(),
            dtype=np.float32
        )

        expected_shape = (
            len(self.dataset),
            self.dimension
        )

        if self.vectors.shape != expected_shape:
            raise ValueError(
                f"Dimensiones incompatibles: "
                f"{self.vectors.shape}; "
                f"esperadas: {expected_shape}"
            )

        if not np.isfinite(self.vectors).all():
            raise ValueError(
                "La base contiene valores vectoriales no finitos."
            )

        self.vector_norms = np.linalg.norm(
            self.vectors,
            axis=1
        )

        if np.any(self.vector_norms <= 0):
            raise ValueError(
                "La base contiene vectores de norma cero."
            )

        if self.normalize and not np.allclose(
            self.vector_norms,
            1.0,
            atol=1e-4
        ):
            raise ValueError(
                "Los embeddings almacenados no estan normalizados."
            )

        self.texts = []
        self.metadata = []

        for index in range(len(self.dataset)):

            text = self.dataset["text"][index].data()["value"]

            metadata = (
                self.dataset["metadata"][index].data()["value"]
            )

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Texto invalido en el registro {index}."
                )

            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Metadatos invalidos en el registro {index}."
                )

            if metadata.get("embedding_model") != self.model_name:
                raise ValueError(
                    f"Modelo incompatible en el registro {index}."
                )

            if metadata.get("embedding_dimension") != self.dimension:
                raise ValueError(
                    f"Dimension incompatible en el registro {index}."
                )

            if metadata.get("embedding_query_prefix") != self.query_prefix:
                raise ValueError(
                    f"Prefijo de consulta incompatible en {index}."
                )

            if metadata.get("embedding_passage_prefix") != self.passage_prefix:
                raise ValueError(
                    f"Prefijo de indexacion incompatible en {index}."
                )

            if metadata.get("embedding_normalized") != self.normalize:
                raise ValueError(
                    f"Normalizacion incompatible en el registro {index}."
                )

            self.texts.append(text)
            self.metadata.append(metadata)

        self.model, self._lock = get_shared_embedding_model(
            model_name=self.model_name,
            device=emb_cfg.get("device", "cpu"),
            local_files_only=bool(
                emb_cfg.get("local_files_only", True)
            ),
            dimension=self.dimension,
        )

    def retrieve(
        self,
        query: str,
        k: int | None = None
    ) -> list[dict[str, Any]]:
        """Recupera fragmentos mediante similitud del coseno."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("La consulta no puede estar vacia.")

        top_k = self.k if k is None else int(k)

        if top_k <= 0:
            raise ValueError("Top-k debe ser mayor que cero.")

        prepared_query = self.query_prefix + query.strip()

        with self._lock:

            query_vector = self.model.encode(
                prepared_query,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False
            )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        if query_vector.shape != (self.dimension,):
            raise ValueError(
                "Dimension incorrecta del vector de consulta."
            )

        if not np.isfinite(query_vector).all():
            raise ValueError(
                "El vector de consulta contiene valores no finitos."
            )

        query_norm = np.linalg.norm(query_vector)

        if query_norm <= 0:
            raise ValueError(
                "El vector de consulta tiene norma cero."
            )

        scores = (
            self.vectors @ query_vector
        ) / (
            self.vector_norms * query_norm
        )

        scores = np.clip(scores, -1.0, 1.0)

        ranking = np.argsort(
            -scores,
            kind="stable"
        )

        results = []
        corpus_chunks = []

        expansion_enabled = self.table_expansion_config["enabled"]

        for raw_index in ranking:

            index = int(raw_index)
            metadata = self.metadata[index]

            section = str(
                metadata.get("section") or ""
            ).strip().casefold()

            if (
                self.exclude_references
                and section in self.excluded_sections
            ):
                continue

            score = float(scores[index])

            if (
                self.minimum_similarity is not None
                and score < self.minimum_similarity
            ):
                continue

            chunk = {
                "text": self.texts[index],
                "score": score,
                "metadata": deepcopy(metadata)
            }

            if len(results) < top_k:
                results.append(chunk)

            if expansion_enabled:
                corpus_chunks.append(chunk)

            elif len(results) >= top_k:
                break

        if expansion_enabled:
            results = expand_table_context(
                retrieved_chunks=results,
                corpus_chunks=corpus_chunks,
                config=self.table_expansion_config,
            )

            if self.inferential_retrieval_config["enabled"]:
                results = supplement_inferential_context(
                    retrieved_chunks=results,
                    corpus_chunks=corpus_chunks,
                    config=self.inferential_retrieval_config,
                    expansion_config=self.table_expansion_config,
                )

        return results


def get_ppa_retriever() -> PPACorpusRetriever:
    """Inicializa el recuperador especializado bajo demanda."""

    global _retriever

    if _retriever is None:

        with _retriever_lock:

            if _retriever is None:

                _retriever = PPACorpusRetriever(
                    load_ppa_config()
                )

    return _retriever


def retrieve_ppa_chunks(
    query: str,
    k: int | None = None
) -> list[dict[str, Any]]:
    """Punto de entrada para el wrapper especializado PPA."""

    return get_ppa_retriever().retrieve(
        query,
        k=k
    )
