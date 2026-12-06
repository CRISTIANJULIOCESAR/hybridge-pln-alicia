"""Estima contextos distribucionales sin cruzar las oraciones del libro."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

OUT = Path(__file__).resolve().parent / "resultados"


def embeddings(sentences, window=3, minimum=3, dimensions=48):
    counts = Counter(w for sentence in sentences for w in sentence)
    terms = sorted(w for w, n in counts.items() if n >= minimum)
    vocab = {w: i for i, w in enumerate(terms)}
    pairs = Counter()
    for sentence in sentences:
        for i, word in enumerate(sentence):
            if word not in vocab:
                continue
            for j in range(max(0, i-window), min(len(sentence), i+window+1)):
                other = sentence[j]
                if i != j and other in vocab:
                    pairs[vocab[word], vocab[other]] += 1
    row, col = np.array(list(pairs)).T
    freq = np.array(list(pairs.values()), dtype=float)
    row_total = np.bincount(row, weights=freq, minlength=len(terms))
    col_total = np.bincount(col, weights=freq, minlength=len(terms))
    ppmi = np.maximum(0, np.log2(freq * freq.sum() / (row_total[row] * col_total[col])))
    matrix = coo_matrix((ppmi, (row, col)), shape=(len(terms), len(terms))).tocsr()
    matrix.eliminate_zeros()
    svd = TruncatedSVD(n_components=min(dimensions, len(terms)-1), random_state=42, n_iter=10)
    return terms, normalize(svd.fit_transform(matrix))


def main():
    chapters = json.loads((OUT / "capitulos.json").read_text())
    sentences = [s for ch in chapters for s in ch["sentences"]]
    terms, vectors = embeddings(sentences)
    np.savez_compressed(OUT / "vectores_distribucionales.npz", terms=terms, vectors=vectors)
    focus = "alice rabbit caterpillar cat hatter hare dormouse tea queen king court jury witness".split()
    positions = np.array([terms.index(w) for w in focus])
    cosine = vectors[positions] @ vectors.T
    with (OUT / "vecinos_semanticos.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lema", "vecino", "coseno"])
        for i, idx in enumerate(positions):
            neighbors = [j for j in np.argsort(-cosine[i]) if j != idx][:5]
            for j in neighbors:
                writer.writerow([terms[idx], terms[j], f"{cosine[i,j]:.4f}"])
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    image = ax.imshow(cosine[:, positions], vmin=-1, vmax=1, cmap="BrBG")
    ax.set_xticks(range(len(focus)), labels=focus, rotation=42, ha="right")
    ax.set_yticks(range(len(focus)), labels=focus)
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, shrink=.78, label="Similitud coseno")
    fig.suptitle("Palabras de Alicia que comparten contexto", x=.08, y=.97, ha="left", fontsize=19)
    fig.text(.08, .905, "13 términos del libro · Ventana de tres palabras por lado", fontsize=11)
    fig.text(.08, .034, "Un valor cercano a 1 indica contextos parecidos. La diagonal compara cada término consigo mismo.", fontsize=9)
    fig.subplots_adjust(left=.15, bottom=.18, top=.87, right=.94)
    fig.savefig(OUT / "02_espacio_distribucional.png", dpi=160, bbox_inches="tight")
    print(f"{vectors.shape[0]} términos con {vectors.shape[1]} componentes.")


if __name__ == "__main__":
    main()
