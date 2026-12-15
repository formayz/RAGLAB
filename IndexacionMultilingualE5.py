
"""Indexación multilingüe permanente para el agente PPA.

Origen: deeplake_db/ppa_docling
Destino: deeplake_db/ppa_docling_e5

Modelo: intfloat/multilingual-e5-base
Dimensiones: 768

No sobrescribe ni modifica las bases existentes.
"""

from pathlib import Path
from copy import deepcopy
from collections import Counter

import deeplake
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent

SOURCE_PATH = PROJECT_ROOT / "deeplake_db" / "ppa_docling"

TARGET_PATH = PROJECT_ROOT / "deeplake_db" / "ppa_docling_e5"

MODEL_NAME = "intfloat/multilingual-e5-base"

EMBEDDING_DIMENSION = 768

BATCH_SIZE = 4


def main():

    print("=" * 60)
    print("INDEXACION MULTILINGUE E5 - AGENTE PPA")
    print("=" * 60)

    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"No existe la base de origen: {SOURCE_PATH}"
        )

    if TARGET_PATH.exists():
        raise FileExistsError(
            f"El destino ya existe: {TARGET_PATH}. "
            "No se permite sobrescribir bases."
        )

    print("\n1. Abriendo base original en modo lectura")

    source = deeplake.load(
        str(SOURCE_PATH),
        read_only=True,
    )

    required_tensors = {"text", "metadata", "embedding"}

    if not required_tensors.issubset(source.tensors):
        raise RuntimeError(
            "La base original no contiene todos "
            "los tensores requeridos."
        )

    total = len(source)

    if total == 0:
        raise RuntimeError("La base original esta vacia.")

    print("Registros originales:", total)

    print("\n2. Recuperando textos y metadatos")

    texts = []
    metadata_list = []

    for index in range(total):

        text = source["text"][index].data()["value"]

        metadata = deepcopy(
            source["metadata"][index].data()["value"]
        )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Texto invalido en registro {index}"
            )

        if not isinstance(metadata, dict):
            raise ValueError(
                f"Metadatos invalidos en registro {index}"
            )

        metadata["previous_embedding_model"] = (
            metadata.get("embedding_model")
        )

        metadata["embedding_model"] = MODEL_NAME
        metadata["embedding_dimension"] = EMBEDDING_DIMENSION
        metadata["embedding_normalized"] = True
        metadata["embedding_passage_prefix"] = "passage: "
        metadata["embedding_query_prefix"] = "query: "

        texts.append(text)
        metadata_list.append(metadata)

    print("Textos recuperados:", len(texts))

    print("\n3. Cargando modelo Multilingual E5")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )

    dimension = model.get_sentence_embedding_dimension()

    if dimension != EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Dimension inesperada: {dimension}"
        )

    print("Modelo:", MODEL_NAME)
    print("Dimensiones:", dimension)
    print("Tamano de lote:", BATCH_SIZE)

    print("\n4. Generando embeddings multilingues")

    passages = [
        "passage: " + text
        for text in texts
    ]

    embeddings = model.encode(
        passages,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        total,
        EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise RuntimeError(
            f"Forma incorrecta: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise RuntimeError(
            "Se encontraron embeddings no finitos."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise RuntimeError(
            "Los embeddings no estan normalizados."
        )

    print("Forma validada:", embeddings.shape)

    del model

    print("\n5. Creando nueva base tensorial")

    target = deeplake.empty(
        str(TARGET_PATH),
        overwrite=False,
    )

    with target:

        target.create_tensor(
            "text",
            htype="text",
        )

        target.create_tensor(
            "metadata",
            htype="json",
        )

        target.create_tensor(
            "embedding",
            htype="embedding",
            dtype=np.float32,
        )

        for index in range(total):

            target.append(
                {
                    "text": texts[index],
                    "metadata": metadata_list[index],
                    "embedding": embeddings[index],
                }
            )

    target.commit(
        "Indexacion Docling con Multilingual E5"
    )

    print("\n6. Verificando la nueva base")

    verified = deeplake.load(
        str(TARGET_PATH),
        read_only=True,
    )

    if len(verified) != total:
        raise RuntimeError(
            "El numero de registros no coincide."
        )

    if tuple(verified["embedding"].shape) != expected_shape:
        raise RuntimeError(
            "Las dimensiones almacenadas no coinciden."
        )

    for index in range(total):

        saved_text = verified["text"][index].data()["value"]

        saved_metadata = (
            verified["metadata"][index].data()["value"]
        )

        if saved_text != texts[index]:
            raise RuntimeError(
                f"Texto diferente en registro {index}"
            )

        if saved_metadata != metadata_list[index]:
            raise RuntimeError(
                f"Metadatos diferentes en registro {index}"
            )

    types = Counter(
        item.get("element_type", "unknown")
        for item in metadata_list
    )

    print("\n" + "=" * 60)
    print("INDEXACION COMPLETADA CORRECTAMENTE")
    print("=" * 60)

    print("Base original:", SOURCE_PATH)
    print("Nueva base:", TARGET_PATH)
    print("Total registros:", len(verified))
    print("Tensores:", list(verified.tensors))
    print("Dimensiones:", verified["embedding"].shape)
    print("Tipos de fragmentos:", dict(types))
    print("Modelo:", MODEL_NAME)
    print("Textos y metadatos verificados.")
    print("Base original conservada en modo lectura.")


if __name__ == "__main__":
    main()
