"""
ДЗ 9. Міні-RAG на Google Gemini API: база знань → чанки → вектори →
пошук із порогом → відповідь із цитуванням джерел.

Запуск:  python mini_rag.py
Ключ береться зі змінної середовища GEMINI_API_KEY (або з файлу .env поруч).
Увесь вивід також записується в rag_log.txt — його здаємо як лог тестів.
"""

import os
import sys

import numpy as np
from google import genai
from google.genai import types

from knowledge_base import KNOWLEDGE_BASE

try:                                    # .env — необов'язково, для зручності
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

EMBED_MODEL = "gemini-embedding-001"
DIM = 768
GEN_MODEL = "gemini-3.5-flash-lite"   # якщо 404 model not found — візьміть актуальну Flash-модель з AI Studio

TOP_K = 3
THRESHOLD = 0.6                  # підбирається за логом scores, див. report.md

NO_ANSWER = "У наданих документах немає інформації для відповіді."


# ---------- лог у файл ----------

class Tee:
    """Дублює все, що друкується, у консоль і у файл."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.console = sys.stdout

    def write(self, text):
        self.console.write(text)
        self.file.write(text)

    def flush(self):
        self.console.flush()
        self.file.flush()


# ---------- Крок 2. Векторизація ----------

def embed(texts, task_type):
    """Перетворює список текстів на список нормалізованих векторів."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM),
    )
    vectors = []
    for e in result.embeddings:
        v = np.array(e.values)
        vectors.append(v / np.linalg.norm(v))   # нормалізація обов'язкова для DIM < 3072
    return vectors


# ---------- Крок 3. Індексація ----------

def build_index(chunks):
    """Додає до кожного чанка вектор; text, meta і vector зберігаються разом."""
    texts = [c["text"] for c in chunks]
    vectors = embed(texts, "RETRIEVAL_DOCUMENT")   # один виклик на всю базу
    return [{**chunk, "vector": vec} for chunk, vec in zip(chunks, vectors)]


# ---------- Крок 4. Пошук із порогом ----------

def search(question, index, k=TOP_K, threshold=THRESHOLD, where=None):
    """Top-k за косинусною подібністю, далі відсікаємо все нижче порогу.

    where — необов'язковий фільтр за метаданими (pre-filtering, додатковий бал),
    наприклад {"source": "Dlia_avtoriv.md"}: шукаємо лише серед таких чанків.
    """
    if where:
        index = [c for c in index if all(c["meta"].get(f) == v for f, v in where.items())]

    q_vec = embed([question], "RETRIEVAL_QUERY")[0]
    scored = [(float(q_vec @ c["vector"]), c) for c in index]
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:k]

    # лог для налагодження — обов'язкова частина завдання
    print(f"\n[ПОШУК] {question}" + (f"   (фільтр: {where})" if where else ""))
    for score, chunk in top:
        mark = "✓" if score > threshold else "✗ нижче порогу"
        print(f"  {score:.3f} | {chunk['meta']['section']}  {mark}")

    return [(s, c) for s, c in top if s > threshold]


# ---------- Крок 5. Промпт і відповідь ----------

def ask(question, index, k=TOP_K, threshold=THRESHOLD, where=None, hits=None):
    """hits — уже готовий результат search() (щоб не шукати двічі в chunk_experiment.py)."""
    if hits is None:
        hits = search(question, index, k, threshold, where)

    if not hits:                 # нічого релевантного — модель навіть не викликаємо
        return NO_ANSWER

    context = "\n\n---\n\n".join(
        f"[Джерело: {c['meta']['source']}, {c['meta']['section']}]\n{c['text']}"
        for _, c in hits
    )

    prompt = f"""Ти — асистент видавництва «Зоряний лист», який відповідає на питання ВИКЛЮЧНО
на основі наданих фрагментів документів.

ПРАВИЛА:
1. Використовуй тільки інформацію з блоку КОНТЕКСТ.
2. Якщо відповіді в контексті немає — напиши рівно: "{NO_ANSWER}"
3. Не додавай інформацію з власних знань.
4. У кінці вкажи джерела у форматі [Джерело: ...].
5. Відповідай стисло, українською мовою.

КОНТЕКСТ:
{context}

ПИТАННЯ: {question}

ВІДПОВІДЬ:"""

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    return response.text.strip()


# ---------- Крок 6. Тест на 6 питаннях ----------

TEST_QUESTIONS = [
    ("Скільки днів іде доставка паперової книжки?",                     "просте"),
    ("Чи можна повернути електронну книжку?",                            "просте"),
    ("Купив роман, прочитав пару сторінок — не моє. Можна здати назад?", "складне, інші слова"),
    ("Як швидко я зможу почати читати, якщо куплю книжку на телефон?",   "складне, інші слова"),
    ("Який зараз курс долара?",                                          "немає в базі"),
    ("Хто виграв чемпіонат світу з футболу?",                            "немає в базі"),
]


def main():
    sys.stdout = Tee("rag_log.txt")

    index = build_index(KNOWLEDGE_BASE)
    print(f"Проіндексовано чанків: {len(index)}")
    print(f"Розмірність вектора: {len(index[0]['vector'])}")
    print(f"Модель генерації: {GEN_MODEL}, top-k: {TOP_K}, поріг: {THRESHOLD}")

    for q, kind in TEST_QUESTIONS:
        print("=" * 70)
        print(f"ПИТАННЯ ({kind}): {q}")
        print(f"ВІДПОВІДЬ: {ask(q, index)}\n")

    # Додатково: pre-filtering за метаданими.
    # Питання про «знижку» без фільтра може зачепити і знижку постійного читача,
    # і передзамовлення; з фільтром шукаємо лише в програмі лояльності.
    print("=" * 70)
    print("ДОДАТКОВО: пошук із фільтром за метаданими")
    q = "Яку знижку я отримаю?"
    print(f"ПИТАННЯ: {q}")
    print(f"ВІДПОВІДЬ: {ask(q, index, where={'source': 'Prohrama_loialnosti.md'})}")


if __name__ == "__main__":
    main()
