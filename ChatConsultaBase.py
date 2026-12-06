import os
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage
from langchain.memory import ConversationSummaryMemory
from api.rag_service import prepare_sources_and_context, retrieve_chunks, validate_citations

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
# FUNCIÓN: BUSCAR EL EMBEDDING MÁS SIMILAR
# ------------------------------------------------------------
def retrieve_top_embedding(cfg: Dict, query: str) -> List[Dict]:
    """Adaptador de consola a la recuperación compartida con metadatos reales."""
    return retrieve_chunks(query)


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

        sources, context = prepare_sources_and_context(retrieved)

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
            + context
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
            # Separar fragmentos recuperados de los que el modelo declara usar;
            # solo se resuelven IDs que existan en el conjunto recuperado.
            answer, supported_sources, _ = validate_citations(answer, sources)
            print("\n🤖 Respuesta del asistente:\n")
            print(answer)
            print("\nFuentes recuperadas:")
            for source in sources:
                print(
                    f"- [{source['id']}] {source['document']} | "
                    f"Página: {source['page']} | "
                    f"Similitud del coseno: {source['similarity']:.4f}"
                )
            print("Fuentes que respaldan la respuesta (IDs citados y validados):")
            if supported_sources:
                for source in supported_sources:
                    print(
                        f"- [{source['id']}] {source['document']} | "
                        f"Página: {source['page']} | "
                        f"Similitud del coseno: {source['similarity']:.4f}"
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
