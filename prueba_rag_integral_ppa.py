import argparse
import asyncio
import json

from api.schemas import RAGChatRequest
from api.rag_wrapper import run_ppa_rag


QUESTIONS = {
    "explicita": (
        "Que caracteristicas demograficas de los productores "
        "porcinos estuvieron asociadas con un mayor numero "
        "de animales seropositivos o positivos al virus "
        "de la PPA en Cerdena, segun el estudio?"
    ),
    "parafraseada": (
        "Que perfiles de las personas responsables de las "
        "explotaciones porcinas se relacionaron con una "
        "mayor cantidad de cerdos afectados por la PPA "
        "en la investigacion realizada en Cerdena?"
    ),
    "sin_evidencia": (
        "Cual fue la eficacia de una vacuna contra la "
        "peste porcina africana aplicada en Colombia "
        "durante el ano 2026, segun el documento?"
    ),
}


def print_section(title, content):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    if isinstance(content, str):
        print(content)
    else:
        print(
            json.dumps(
                content,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )


async def main():

    parser = argparse.ArgumentParser(
        description="Evaluacion integral del agente RAG PPA"
    )

    parser.add_argument(
        "scenario",
        choices=QUESTIONS.keys(),
        help="Escenario academico que se desea evaluar",
    )

    args = parser.parse_args()

    question = QUESTIONS[args.scenario]

    print_section("ESCENARIO", args.scenario)
    print_section("PREGUNTA", question)

    request = RAGChatRequest(
        question=question,
        history=[],
    )

    response = await run_ppa_rag(request)

    data = response.model_dump(mode="json")

    print_section(
        "RESPUESTA FINAL",
        data["answer"],
    )

    print_section(
        "ESTADO GENERAL",
        {
            "status": data["status"],
            "abstained": data["abstained"],
            "semantic_verified": data["semantic_verified"],
            "human_review_required": data["human_review_required"],
            "error_code": data.get("error_code"),
        },
    )

    print_section(
        "AGENTE",
        data["agent"],
    )

    print_section(
        "MODELO UTILIZADO",
        data["model"],
    )

    print_section(
        "FUENTES RECUPERADAS",
        data["sources_retrieved"],
    )

    print_section(
        "FUENTES CITADAS",
        data["sources_cited"],
    )

    print_section(
        "REPARACION DE CITAS",
        data["validation"]["citation_repair"],
    )

    print_section(
        "VALIDACION ESTRUCTURAL",
        data["validation"]["structural"],
    )

    print_section(
        "VALIDACION NUMERICA",
        data["validation"]["numeric"],
    )

    print_section(
        "VALIDACION SEMANTICA",
        data["validation"]["semantic"],
    )

    print_section(
        "ADVERTENCIAS",
        data["warnings"],
    )

    print_section(
        "RESUMEN DE EVALUACION",
        {
            "scenario": args.scenario,
            "status": data["status"],
            "retrieved_sources": len(data["sources_retrieved"]),
            "cited_sources": len(data["sources_cited"]),
            "citation_repair": data["validation"]["citation_repair"]["status"],
            "structural_validation": data["validation"]["structural"]["status"],
            "numeric_validation": data["validation"]["numeric"]["status"],
            "semantic_verified": data["semantic_verified"],
            "human_review_required": data["human_review_required"],
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
