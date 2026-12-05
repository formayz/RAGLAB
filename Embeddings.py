"""Explorador interactivo de embeddings para cualquier lista de textos.

Escribe tantos textos como quieras, uno por línea, y termina con ``salir``.
Después puedes elegir PCA o t-SNE para visualizar la cercanía semántica.
"""

from __future__ import annotations

import textwrap
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXIT_COMMANDS = {"salir", "exit", "quit", "fin"}


def leer_textos() -> list[str]:
    """Lee una lista libre de textos desde la terminal."""
    print("Explorador general de embeddings")
    print("Ingresa cualquier palabra, frase o párrafo, uno por línea.")
    print("Escribe 'salir' cuando hayas terminado.\n")

    textos: list[str] = []
    while True:
        texto = input(f"Texto {len(textos) + 1}: ").strip()
        if texto.lower() in EXIT_COMMANDS:
            break
        if texto:
            textos.append(texto)
        else:
            print("El texto no puede estar vacío.")
    return textos


def reducir_embeddings(embeddings: np.ndarray, metodo: str) -> np.ndarray:
    """Reduce embeddings a dos dimensiones con PCA o t-SNE."""
    if len(embeddings) < 2:
        raise ValueError("Se necesitan al menos dos textos para visualizar.")

    metodo = metodo.lower()
    if metodo == "pca":
        return PCA(n_components=2).fit_transform(embeddings)

    if len(embeddings) < 4:
        raise ValueError("t-SNE necesita al menos cuatro textos; usa PCA.")

    perplexity = min(30.0, max(2.0, float(len(embeddings) - 1) / 3))
    try:
        tsne = TSNE(
            n_components=2, perplexity=perplexity, learning_rate="auto",
            max_iter=1000, init="pca", random_state=42,
        )
    except TypeError:  # Compatibilidad con scikit-learn anterior.
        tsne = TSNE(
            n_components=2, perplexity=perplexity, learning_rate="auto",
            n_iter=1000, init="pca", random_state=42,
        )
    return tsne.fit_transform(embeddings)


def _etiqueta(texto: str, limite: int = 42) -> str:
    """Acorta y parte etiquetas largas para que no tapen el gráfico."""
    texto = " ".join(texto.split())
    if len(texto) > limite:
        texto = texto[: limite - 1].rstrip() + "…"
    return "\n".join(textwrap.wrap(texto, width=22))


def graficar_embeddings(
    textos: Sequence[str], coords: np.ndarray, metodo: str
) -> None:
    """Genera una visualización limpia, etiquetada y apta para presentaciones."""
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(13, 8), dpi=120)
    fig.patch.set_facecolor("#F5F7FB")
    ax.set_facecolor("#FFFFFF")

    colores = plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(textos)))
    ax.scatter(
        coords[:, 0], coords[:, 1], s=360, c="#172033", alpha=0.10,
        linewidths=0, zorder=1,
    )
    ax.scatter(
        coords[:, 0], coords[:, 1], s=210, c=colores,
        edgecolors="white", linewidths=2, alpha=0.96, zorder=2,
    )

    etiquetas = []
    for indice, (texto, (x, y), color) in enumerate(zip(textos, coords, colores), 1):
        texto_completo = " ".join(texto.split())
        etiqueta = ax.annotate(
            f"{indice}. {textwrap.fill(texto_completo, width=28)}", xy=(x, y),
            xytext=(7, 7), textcoords="offset points", fontsize=8.5,
            color="#24324A",
            bbox={
                "boxstyle": "round,pad=0.25,rounding_size=0.18",
                "facecolor": "white", "edgecolor": color,
                "linewidth": 1.1, "alpha": 0.94,
            }, arrowprops={"arrowstyle": "-", "color": "#CBD5E1", "lw": 0.7,
                           "shrinkA": 3, "shrinkB": 8}, zorder=3,
        )
        etiquetas.append(etiqueta)

    ax.set_title(
        "Mapa semántico de tus textos", loc="left", fontsize=21,
        fontweight="bold", color="#172033", pad=24,
    )
    ax.text(
        0, 1.02, f"Cada punto representa un texto · reducción: {metodo}",
        transform=ax.transAxes, fontsize=11, color="#64748B", va="bottom",
    )
    ax.set_xlabel("Dimensión semántica 1", color="#52627A", labelpad=10)
    ax.set_ylabel("Dimensión semántica 2", color="#52627A", labelpad=10)
    ax.grid(True, color="#DCE3EE", linestyle="--", linewidth=0.8, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.8)
    ax.tick_params(colors="#64748B")

    leyenda = Line2D(
        [0], [0], marker="o", color="w", label=f"{len(textos)} textos ingresados",
        markerfacecolor="#4F46E5", markersize=10,
    )
    ax.legend(
        handles=[leyenda], loc="upper center", bbox_to_anchor=(0.5, -0.14),
        frameon=True,
        facecolor="white", edgecolor="#E2E8F0",
    )
    fig.text(
        0.01, 0.015,
        "Puntos cercanos indican mayor similitud semántica aproximada.",
        fontsize=9, color="#64748B",
    )

    def ajustar_etiquetas(_evento=None) -> None:
        """Distribuye etiquetas con una pasada y sin renderizados por candidato."""
        # Se obtienen renderer, puntos y límites una vez por actualización. Las
        # estimaciones de cajas usan ancho de texto (caracteres) y alto de línea,
        # evitando pedir a Matplotlib que mida/renderice en el bucle de búsqueda.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_box = ax.get_window_extent(renderer)
        point_px = ax.transData.transform(coords)
        dpi_scale = fig.dpi / 72.0
        point_radius = 10.0
        placed = []
        candidates = ((7, 7), (-7, 7), (7, -7), (-7, -7),
                      (0, 11), (0, -11), (11, 0), (-11, 0),
                      (16, 10), (-16, 10), (16, -10), (-16, -10))

        def aproximar_caja(indice, ox, oy):
            lineas = (f"{indice}. {textwrap.fill(' '.join(textos[indice - 1].split()), width=28)}").splitlines()
            ancho = min(max((len(linea) for linea in lineas), default=1) * 4.9 + 10, axes_box.width * 0.42)
            alto = max(1, len(lineas)) * 12.0 + 8
            px, py = point_px[indice - 1]
            x0 = px + ox * dpi_scale if ox >= 0 else px + ox * dpi_scale - ancho
            y0 = py + oy * dpi_scale if oy >= 0 else py + oy * dpi_scale - alto
            return (x0, y0, x0 + ancho, y0 + alto)

        for indice, etiqueta in enumerate(etiquetas, 1):
            etiqueta.set_fontsize(8.5)
            px, py = point_px[indice - 1]
            best = None
            for ox, oy in candidates:
                box = aproximar_caja(indice, ox, oy)
                outside = (max(0, axes_box.x0 - box[0]) + max(0, box[2] - axes_box.x1)
                           + max(0, axes_box.y0 - box[1]) + max(0, box[3] - axes_box.y1))
                overlap_labels = sum(not (box[2] <= other[0] or box[0] >= other[2]
                                          or box[3] <= other[1] or box[1] >= other[3])
                                    for other in placed)
                overlap_points = sum(box[0] - point_radius <= qx <= box[2] + point_radius
                                     and box[1] - point_radius <= qy <= box[3] + point_radius
                                     for j, (qx, qy) in enumerate(point_px, 1) if j != indice)
                score = outside * 10000 + overlap_points * 1000 + overlap_labels * 1000 + abs(ox) + abs(oy)
                if best is None or score < best[0]:
                    best = (score, ox, oy, box)
                if score == abs(ox) + abs(oy):
                    break
            _, ox, oy, box = best
            etiqueta.set_position((ox, oy))
            etiqueta.set_ha("left" if ox >= 0 else "right")
            etiqueta.set_va("bottom" if oy >= 0 else "top")
            moved = (ox, oy) != (7, 7)
            etiqueta.arrow_patch.set_visible(moved)
            placed.append(box)
        fig.canvas.draw()

    fig.subplots_adjust(left=0.12, right=0.88, top=0.86, bottom=0.20)
    ajustar_etiquetas()
    fig.canvas.mpl_connect("resize_event", ajustar_etiquetas)
    plt.show()


def main() -> None:
    textos = leer_textos()
    if len(textos) < 2:
        print("\nIngresa al menos dos textos para generar el mapa.")
        return

    print(f"\nCargando modelo de embeddings: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = np.asarray(
        model.encode(textos, normalize_embeddings=True), dtype=np.float32
    )
    print(f"Embeddings generados: {len(textos)} textos × {embeddings.shape[1]} dimensiones.")

    print("\nMétodo de visualización:")
    print("1. PCA  - rápido y estable (recomendado)")
    print("2. t-SNE - explora agrupaciones locales")
    opcion = input("Selecciona [1/2, Enter=PCA]: ").strip()
    metodo = "t-SNE" if opcion == "2" else "PCA"

    try:
        coords = reducir_embeddings(embeddings, metodo)
    except ValueError as error:
        print(f"\n{error}")
        return

    print(f"Mostrando visualización con {metodo}.")
    graficar_embeddings(textos, coords, metodo)


if __name__ == "__main__":
    main()
