"""Separa capítulos y lematiza la edición inglesa de Alicia."""
import json
import re
import unicodedata
from pathlib import Path

from nltk import pos_tag_sents
from nltk.corpus import gutenberg, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados"
CHAPTER = re.compile(r"^[ \t]*CHAPTER ([IVX]+)\.?[ \t]*(.*)$", re.MULTILINE)
TAGS = {"J": "a", "V": "v", "N": "n", "R": "r"}
STOP = set(ENGLISH_STOP_WORDS) - {"no", "nor", "not", "never"}
FORMS = {"n't": "not", "'m": "am", "'ve": "have", "'re": "are", "'ll": "will"}


def chapters(text):
    headers = list(CHAPTER.finditer(text))
    for i, heading in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        body = text[heading.end():end].strip()
        title = heading.group(2).strip()
        if not title:
            title, body = body.split("\n", 1)
        yield heading.group(1), title.strip(), body.replace("THE END", "")


def main():
    source = ROOT / "datos" / "alice.txt"
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        source.write_text(gutenberg.raw("carroll-alice.txt"), encoding="utf-8")
    text = unicodedata.normalize("NFKC", source.read_text(encoding="utf-8"))
    tokenizer, lemmatizer = TreebankWordTokenizer(), WordNetLemmatizer()
    records = []
    for number, title, body in chapters(text):
        passages = re.split(r'[.!?]+(?:[\x27"]+)?\s+|\n\s*\n', body)
        sentences = [tokenizer.tokenize(" ".join(s.split())) for s in passages if s.strip()]
        clean = []
        for sentence in pos_tag_sents(sentences, lang="eng"):
            words = []
            for word, tag in sentence:
                token = FORMS.get(word.lower(), word.lower())
                if not token.isalpha() or len(token) < 2:
                    continue
                lemma = lemmatizer.lemmatize(token, TAGS.get(tag[0], wordnet.NOUN))
                if lemma not in STOP:
                    words.append(lemma)
            if words:
                clean.append(words)
        records.append({"number": number, "title": title, "sentences": clean})
    if len(records) != 12:
        raise ValueError("Se esperaban los doce capítulos de Alicia.")
    OUT.mkdir(exist_ok=True)
    (OUT / "capitulos.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    with (OUT / "texto_procesado.txt").open("w", encoding="utf-8") as out:
        for ch in records:
            print(f"CHAPTER {ch['number']}. {ch['title']}", file=out)
            for sentence in ch["sentences"]:
                print(" ".join(sentence), file=out)
            print(file=out)
    print("12 capítulos procesados")


if __name__ == "__main__":
    main()
