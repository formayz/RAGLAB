import os
import json
import re
import time
import numpy as np
import warnings
from pathlib import Path
from typing import Dict, List, Tuple
import deeplake
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage
from langchain.memory import ConversationSummaryMemory

# ------------------------------------------------------------
# CONFIGURACIÓN INICIAL
# ------------------------------------------------------------
warnings.filterwarnings("ignore")
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ------------------------------------------------------------
# FUNCIÓN: CARGAR CONFIGURACIÓN
# ------------------------------------------------------------
def load_config(path: str) -> Dict:
    """Carga y valida el archivo de configuración JSON."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / "secrets" / ".env"


# ------------------------------------------------------------
# FUNCIÓN: CALCULAR SIMILITUD DEL COSENO
# ------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Devuelve la similitud del coseno entre dos vectores."""
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom) if denom != 0 else 0.0


# ------------------------------------------------------------
# FUNCIÓN: BUSCAR EL EMBEDDING MÁS SIMILAR
# ------------------------------------------------------------
def retrieve_top_embedding(cfg: Dict, query: str) -> List[Dict]:
    """
    Devuelve hasta k fragmentos ordenados por similitud, con sus metadatos reales.
    """

    # Parámetros de la configuración
    dl_cfg = cfg["deeplake"]
    emb_cfg = cfg["embedding"]
    k = int(cfg["retrieval"].get("k", 5))
    if k <= 0:
        raise ValueError("retrieval.k debe ser mayor que cero")

    dataset_path = Path(dl_cfg["dataset_path"])
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    dataset_path = dataset_path.expanduser().resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"No se encontró la base DeepLake en: {dataset_path}")

    # Cargar embeddings y la base local sin inicializar el cliente remoto de Activeloop.
    embeddings = HuggingFaceEmbeddings(
        model_name=emb_cfg["model_name"],
        model_kwargs={"device": emb_cfg.get("device", "cpu")},
        encode_kwargs={"normalize_embeddings": bool(emb_cfg.get("normalize_embeddings", True))}
    )
    dataset = deeplake.load(
        str(dataset_path),
        read_only=bool(dl_cfg.get("read_only", True)),
        verbose=False,
    )
    dataset.checkout("main")

    # Buscar los k más similares usando los embeddings almacenados.
    q_vec = np.array(embeddings.embed_query(query), dtype=np.float32)
    d_vecs = np.array(dataset["embedding"].numpy(), dtype=np.float32)
    scores = [cosine_similarity(q_vec, d) for d in d_vecs]
    top_indices = np.argsort(scores)[::-1][: min(k, len(scores))]
    texts = dataset["text"].data(aslist=True)["value"]
    metadata_values = dataset["metadata"].data(aslist=True)["value"]

    print(f"\nTop {k} resultados por similitud del coseno:")
    results = []
    for rank, index in enumerate(top_indices, start=1):
        index = int(index)
        raw_metadata = metadata_values[index]
        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
        score = float(scores[index])
        results.append({
            "text": str(texts[index]),
            "score": score,
            "metadata": metadata,
        })
        print(f"[{rank}] cos={score:.4f}")
    print("-" * 80)

    return results


# ------------------------------------------------------------
# FUNCIÓN PRINCIPAL: CHAT CON RAG Y MEMORIA
# ------------------------------------------------------------
def chat_with_rag(cfg: Dict):
    """Inicia un chat que usa Deep Lake como base de contexto y memoria conversacional resumida."""

    # Cargar API key
    load_dotenv(ENV_FILE)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("No se encontró OPENAI_API_KEY en el archivo .env")

    # Configurar LLM
    llm_cfg = cfg["llm"]
    llm = ChatOpenAI(
        openai_api_base=llm_cfg["api_base"],
        openai_api_key=api_key,
        model_name=llm_cfg["model_name"],
        temperature=float(llm_cfg["temperature"])
    )

    # Configurar memoria conversacional
    mem_cfg = cfg.get("memory", {})
    memory = None
    if mem_cfg.get("enabled", False):
        print(f"Memoria conversacional activada ({mem_cfg['type']}) con modelo: {mem_cfg['summary_model']}")
        memory = ConversationSummaryMemory(
            llm=llm,
            return_messages=True,
            max_token_limit=int(mem_cfg.get("max_summary_length", 1000))
        )

    system_instruction = cfg.get("system_instruction", "Responde de forma clara y precisa.")

    print("\nRAG con memoria conversacional listo. Escribe 'salir' para terminar.\n")

    while True:
        user_input = input("👤 Usuario: ").strip()
        if user_input.lower() in {"salir", "exit", "quit"}:
            print("Fin de la sesión.")
            break
        if not user_input:
            continue

        # Recuperar hasta k fragmentos y preparar sus fuentes verificables.
        retrieved = retrieve_top_embedding(cfg, user_input)
        if not retrieved or not any(item["text"].strip() for item in retrieved):
            print("\nNo existe evidencia suficiente en los fragmentos recuperados.")
            continue

        sources = []
        context_chunks = []
        for index, item in enumerate(retrieved, start=1):
            metadata = item["metadata"]
            source_path = metadata.get("source")
            document_name = Path(str(source_path)).name if source_path else None
            page_label = metadata.get("page_label")
            if page_label not in (None, ""):
                page = str(page_label)
            elif metadata.get("page") is not None:
                # PyPDFLoader guarda page con índice base cero.
                page = str(int(metadata["page"]) + 1)
            else:
                page = None
            source = {
                "id": f"F{index}",
                "document": document_name or "no disponible",
                "page": page or "no disponible",
                "score": item["score"],
            }
            sources.append(source)
            context_chunks.append(
                f"[{source['id']}] Documento: {source['document']}; "
                f"página: {source['page']}; similitud del coseno: "
                f"{source['score']:.4f}.\n{item['text']}"
            )

        # Construir prompt combinado
        Meta_prompt = (
            f"{system_instruction}\n\n"
            "Responde en español, exclusivamente con evidencia de los fragmentos. "
            "No inventes información, fuentes ni páginas. Si la evidencia no basta, "
            "indica expresamente: 'No existe evidencia suficiente en los fragmentos "
            "recuperados.' Cita en la respuesta los identificadores [F#] que realmente "
            "respaldan cada afirmación. Termina con una línea 'Fuentes usadas: [F1], ...' "
            "que contenga solo identificadores de fragmentos que apoyen la respuesta.\n\n"
            "Fragmentos recuperados (ordenados por similitud):\n"
            + "\n\n".join(context_chunks)
            + "\n\n-----------------------------------------------------------------\n"
            f"Pregunta del usuario:\n{user_input}"
        )

        # Agregar memoria previa si existe
        messages = []
        if memory:
            memory.save_context({"input": user_input}, {"output": ""})
            messages = memory.chat_memory.messages

        # Enviar al modelo
        try:
            response = llm.invoke([HumanMessage(content=Meta_prompt)])
            answer = response.content.strip()
            print("\n🤖 Respuesta del asistente:\n")
            print(answer)

            # Separar fragmentos recuperados de los que el modelo declara usar;
            # solo se resuelven IDs que existan en el conjunto recuperado.
            cited_ids = set(re.findall(r"\[F(\d+)\]", answer))
            supported_sources = [
                source for source in sources
                if source["id"][1:] in cited_ids
            ]
            print("\nFuentes recuperadas:")
            for source in sources:
                print(
                    f"- [{source['id']}] {source['document']} | "
                    f"Página: {source['page']} | "
                    f"Similitud del coseno: {source['score']:.4f}"
                )
            print("Fuentes que respaldan la respuesta (IDs citados y validados):")
            if supported_sources:
                for source in supported_sources:
                    print(
                        f"- [{source['id']}] {source['document']} | "
                        f"Página: {source['page']} | "
                        f"Similitud del coseno: {source['score']:.4f}"
                    )
            else:
                print("- No se identificaron fuentes citadas válidas.")
            print("-" * 80)

            # Actualizar memoria con la respuesta
            if memory:
                memory.save_context({"input": user_input}, {"output": answer})

            time.sleep(1)

        except Exception as e:
            print(f"Error al consultar el modelo: {e}")


# ------------------------------------------------------------
# PUNTO DE ENTRADA
# ------------------------------------------------------------
if __name__ == "__main__":
    config_file = PROJECT_ROOT / "config.json"
    cfg = load_config(config_file)
    chat_with_rag(cfg)
