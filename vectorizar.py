"""Representa los doce capítulos con bolsa de palabras y TF-IDF."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import save_npz
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

OUT = Path(__file__).resolve().parent / "resultados"


def main():
    chapters = json.loads((OUT / "capitulos.json").read_text())
    docs = [" ".join(w for s in ch["sentences"] for w in s) for ch in chapters]
    counter = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
    bow = counter.fit_transform(docs)
    words = counter.get_feature_names_out()
    weights = TfidfTransformer().fit_transform(bow)
    save_npz(OUT / "conteos_capitulos.npz", bow)
    save_npz(OUT / "tfidf_capitulos.npz", weights)
    (OUT / "vocabulario.txt").write_text("\n".join(words) + "\n")
    with (OUT / "terminos_por_capitulo.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["capitulo", "titulo", "lema", "conteo", "tfidf"])
        for i, ch in enumerate(chapters):
            row = weights[i].toarray().ravel()
            for j in np.argsort(-row, kind="stable")[:8]:
                writer.writerow([ch["number"], ch["title"], words[j], bow[i, j], f"{row[j]:.5f}"])
    pca = PCA(n_components=2)
    points = pca.fit_transform(weights.toarray())
    fig, (ax, key) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.45, 1]})
    ax.scatter(*points.T, c="#176e72", s=65, edgecolors="white", zorder=3)
    for point, ch in zip(points, chapters):
        ax.annotate(ch["number"], point, xytext=(6, 6), textcoords="offset points")
    ax.margins(.15)
    ax.set_xlabel(f"Componente 1 · {pca.explained_variance_ratio_[0]:.1%} de variación")
    ax.set_ylabel(f"Componente 2 · {pca.explained_variance_ratio_[1]:.1%}")
    ax.grid(alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    key.axis("off")
    for r, ch in enumerate(chapters):
        key.text(.01, .94-r*.078, ch["number"], color="#176e72", weight="bold")
        key.text(.15, .94-r*.078, ch["title"], fontsize=10)
    fig.suptitle("¿Qué capítulos de Alicia comparten vocabulario?", x=.07, ha="left", fontsize=20)
    fig.text(.07, .025, "Cada punto representa un capítulo. PCA proyecta los doce vectores TF-IDF sobre dos dimensiones.")
    fig.subplots_adjust(left=.075, right=.99, bottom=.16, top=.85, wspace=.12)
    fig.savefig(OUT / "01_capitulos_tfidf.png", dpi=160, bbox_inches="tight")
    print(f"{bow.shape[0]} capítulos por {bow.shape[1]} lemas.")


if __name__ == "__main__":
    main()
