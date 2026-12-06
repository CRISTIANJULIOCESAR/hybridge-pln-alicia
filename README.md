# Alicia en doce capítulos

Este proyecto analiza los 12 capítulos de *Alice's Adventures in Wonderland*, de Lewis Carroll (1865), en su edición inglesa del corpus Gutenberg de NLTK. Al ejecutar el primer script se guarda el original en datos/alice.txt. Los scripts separan capítulos, lematizan por categoría gramatical, comparan TF-IDF y construyen vectores densos a partir del contexto de cada palabra.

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

## Resultados comprobados

El flujo procesó 10,146 lemas en 12 capítulos. Las matrices de conteos y TF-IDF tienen 1,715 columnas. El modelo distribucional produjo 701 vectores de 48 componentes.

En resultados/ se generan el texto lematizado, las matrices, los vecinos más próximos y dos figuras llamadas 01_capitulos_tfidf.png y 02_espacio_distribucional.png. Las entregas de Hybridge incluyen los archivos ya generados en ZIP para cada etapa.
