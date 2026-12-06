# Alicia en doce capítulos

Este proyecto analiza los 12 capítulos de *Alice's Adventures in Wonderland*, de Lewis Carroll (1865), en su edición inglesa del corpus Gutenberg de NLTK. Se conserva el original en datos/alice.txt. Los scripts separan capítulos, lematizan por categoría gramatical, comparan TF-IDF y construyen vectores densos a partir del contexto de cada palabra.

## Reproducir el análisis

Desde la raíz, con Python 3.13:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader gutenberg wordnet averaged_perceptron_tagger_eng
python normalizar.py
python vectorizar.py
python semantica.py
```

La primera etapa guarda el texto lematizado y el original. La segunda obtiene la bolsa de palabras, los pesos TF-IDF y la proyección de los capítulos. La tercera cuenta coocurrencias en ventanas de tres lemas por lado sin cruzar oraciones y aplica PPMI y SVD. Las similitudes se interpretan en el contexto de este libro.

![Capítulos en el espacio TF-IDF](resultados/01_capitulos_tfidf.png)

![Similitud entre los contextos de los personajes](resultados/02_espacio_distribucional.png)
