"""
Крок 7. Експеримент із розміром чанка.

Один довгий текст (long_text.txt, ~800 слів) ріжемо двома способами:
  A — по 200 символів, overlap 0
  B — по 800 символів, overlap 100
Індексуємо кожен варіант окремо і ставимо обом однакові 3 питання.
Для кожного: top-3 scores, знайдений фрагмент і відповідь моделі.

Запуск:  python chunk_experiment.py   (вивід дублюється в chunk_log.txt)
"""

import sys
from pathlib import Path

from mini_rag import THRESHOLD, TOP_K, Tee, ask, embed, search

VARIANTS = {
    "A (200 символів, overlap 0)": (200, 0),
    "B (800 символів, overlap 100)": (800, 100),
}

QUESTIONS = [
    # факт з кількома цифрами в одному довгому реченні — перевіряємо, чи не обріжеться
    "Скільки триває кожен етап редагування рукопису?",
    # відповідь розкидана на два сусідні речення
    "Коли друкують додатковий наклад книжки?",
    # питання іншими словами, ніж у тексті
    "Що буде, якщо я затягну з доопрацюванням тексту?",
]


def split_text(text, size, overlap):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_variant_index(text, size, overlap):
    chunks = split_text(text, size, overlap)
    vectors = embed(chunks, "RETRIEVAL_DOCUMENT")   # один виклик на весь варіант
    return [
        {"text": t, "vector": v,
         "meta": {"source": "long_text.txt", "section": f"фрагмент {i}/{len(chunks)}"}}
        for i, (t, v) in enumerate(zip(chunks, vectors), 1)
    ]


def main():
    sys.stdout = Tee("chunk_log.txt")
    text = Path(__file__).with_name("long_text.txt").read_text(encoding="utf-8")
    print(f"Текст: {len(text.split())} слів, {len(text)} символів. "
          f"top-k: {TOP_K}, поріг: {THRESHOLD}")

    indexes = {}
    for name, (size, overlap) in VARIANTS.items():
        indexes[name] = build_variant_index(text, size, overlap)
        print(f"Варіант {name}: {len(indexes[name])} чанків")

    for q in QUESTIONS:
        for name, index in indexes.items():
            print("=" * 70)
            print(f"ВАРІАНТ {name}")
            hits = search(q, index)                 # друкує top-3 зі scores
            if hits:
                top = hits[0][1]["text"].replace("\n", " ")
                print(f"TOP-1 ФРАГМЕНТ: «{top}»")
            answer = ask(q, index, hits=hits)       # той самий результат пошуку, без повторного виклику
            print(f"ВІДПОВІДЬ: {answer}\n")


if __name__ == "__main__":
    main()
