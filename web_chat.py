"""
Веб-чат для міні-RAG (ДЗ 9) з регуляцією чанків.

Той самий конвеєр, що й у mini_rag.py: питання → вектор → top-k → поріг →
промпт → відповідь з джерелами. У бічній панелі можна вибрати базу і
змінити розмір чанка, перекриття, top-k і поріг. Під кожною відповіддю
видно знайдені чанки зі scores і налаштування, з якими її отримано.

Запуск:
    .venv\\Scripts\\streamlit run web_chat.py
"""

import uuid
from pathlib import Path

import numpy as np
import streamlit as st

from chunk_experiment import split_text
from knowledge_base import KNOWLEDGE_BASE
from mini_rag import DIM, EMBED_MODEL, GEN_MODEL, NO_ANSWER, THRESHOLD, TOP_K, ask, embed

st.set_page_config(page_title="Міні-RAG «Зоряний лист»", page_icon=":material/auto_stories:")

LONG_TEXT = Path(__file__).with_name("long_text.txt").read_text(encoding="utf-8")

SOURCES = {
    "faq": "FAQ (12 готових чанків)",
    "long": "long_text.txt (своя нарізка)",
    "both": "Обидва",
}

SUGGESTIONS = {
    "long": ["Скільки триває кожен етап редагування рукопису?",
             "Коли друкують додатковий наклад книжки?",
             "Що буде, якщо я затягну з доопрацюванням тексту?"],
    "faq": ["Скільки днів іде доставка паперової книжки?",
            "Чи можна повернути електронну книжку?",
            "Який зараз курс долара?"],
}


# ---------- індекси (кешуються: однакові налаштування не векторизуються вдруге) ----------

@st.cache_data(show_spinner="Векторизую FAQ…")
def faq_index() -> list[dict]:
    vectors = embed([c["text"] for c in KNOWLEDGE_BASE], "RETRIEVAL_DOCUMENT")
    return [{**c, "vector": v} for c, v in zip(KNOWLEDGE_BASE, vectors)]


@st.cache_data(show_spinner="Нарізаю й векторизую long_text.txt…", max_entries=30)
def long_index(size: int, overlap: int) -> list[dict]:
    chunks = split_text(LONG_TEXT, size, overlap)
    vectors = embed(chunks, "RETRIEVAL_DOCUMENT")   # один виклик: чанків завжди < 100
    return [{"text": t, "vector": v,
             "meta": {"source": "long_text.txt", "section": f"фрагмент {i}/{len(chunks)}"}}
            for i, (t, v) in enumerate(zip(chunks, vectors), 1)]


def search_all(question: str, index: list[dict], k: int) -> list[tuple[float, dict]]:
    """Top-k без порогу — щоб показати й відсіяні чанки (✗)."""
    q = embed([question], "RETRIEVAL_QUERY")[0]
    scored = sorted(((float(q @ c["vector"]), c) for c in index), key=lambda x: x[0], reverse=True)
    return scored[:k]


def show_found(found: list[dict], cfg: dict) -> None:
    passed = sum(f["score"] > cfg["threshold"] for f in found)
    label = f"Знайдено: {passed} з {len(found)} пройшли поріг · {cfg['label']}"
    with st.expander(label, icon=":material/search:", type="compact"):
        for f in found:
            mark = ":green[✓]" if f["score"] > cfg["threshold"] else ":red[✗]"
            st.markdown(f"{mark} `{f['score']:.3f}` **{f['source']}** — {f['section']} · {len(f['text'])} симв.")
            st.caption(f["text"])


# ---------- стан ----------
st.session_state.setdefault("messages", [])
# початкові значення повзунків (кнопки A/B і підрізання перекриття змінюють їх через session_state)
for key, value in {"size": 800, "overlap": 100, "top_k": TOP_K, "threshold": THRESHOLD}.items():
    st.session_state.setdefault(key, value)

# ---------- бічна панель ----------
with st.sidebar:
    st.button("Новий діалог", icon=":material/edit_square:", width="stretch",
              on_click=lambda: st.session_state.update(messages=[]))

    st.subheader("База знань")
    source = st.segmented_control("Де шукати", list(SOURCES), default="both", required=True,
                                  format_func=SOURCES.get, key="source")

    st.subheader("Чанки long_text.txt")
    disabled = source == "faq"
    size = st.slider("Розмір чанка, символів", 100, 2000, step=50, key="size", disabled=disabled,
                     help="200 — як варіант A з кроку 7, 800 — як варіант B.")
    if st.session_state.get("overlap", 0) > size // 2:   # розмір зменшили — підрізаємо перекриття
        st.session_state.overlap = size // 2
    overlap = st.slider("Перекриття, символів", 0, size // 2, step=10,
                        key="overlap", disabled=disabled,
                        help="Скільки символів кінця чанка повторюється на початку наступного.")
    n_chunks = len(split_text(LONG_TEXT, size, overlap))
    st.caption(f"{len(LONG_TEXT)} символів → **{n_chunks}** чанків")
    with st.container(horizontal=True):
        st.button("A: 200 / 0", type="tertiary", disabled=disabled,
                  on_click=lambda: st.session_state.update(size=200, overlap=0))
        st.button("B: 800 / 100", type="tertiary", disabled=disabled,
                  on_click=lambda: st.session_state.update(size=800, overlap=100))

    st.subheader("Пошук")
    top_k = st.slider("top-k", 1, 6, key="top_k")
    threshold = st.slider("Поріг подібності", 0.40, 0.90, step=0.01, key="threshold",
                          help="Чанки з score нижче не потрапляють у промпт. "
                               "Якщо не пройшов жоден — LLM не викликається.")

# ---------- індекс для поточних налаштувань ----------
try:
    index = []
    if source in ("faq", "both"):
        index += faq_index()
    if source in ("long", "both"):
        index += long_index(size, overlap)
except Exception as e:   # ключ / ліміт / мережа
    st.error(f"Не вдалося векторизувати базу: {e}", title="Помилка Gemini API")
    st.stop()

def pick(label: str, key: str, options: list[str], help: str) -> list[str]:
    """Мультивибір, який сам прибирає значення, що зникли з options (змінили базу)."""
    if key in st.session_state:
        st.session_state[key] = [v for v in st.session_state[key] if v in options]
    return st.multiselect(label, options, key=key, placeholder="усі", help=help)


with st.sidebar:
    st.subheader("Фільтр за метаданими")
    all_sources = list(dict.fromkeys(c["meta"]["source"] for c in index))
    f_sources = pick("Документ (source)", "f_sources", all_sources,
                     "Шукати лише в чанках із цих документів. Порожньо — у всіх.")
    in_sources = [c for c in index if not f_sources or c["meta"]["source"] in f_sources]
    all_sections = [s for s in dict.fromkeys(c["meta"]["section"] for c in in_sources)
                    if not s.startswith("фрагмент")]   # фрагменти long_text — не розділи
    f_sections = pick("Розділ (section)", "f_sections", all_sections,
                      "Звузити ще до конкретних розділів FAQ. Порожньо — усі розділи.")
    search_index = [c for c in in_sources if not f_sections or c["meta"]["section"] in f_sections]
    if f_sources or f_sections:
        st.caption(f"Пошук серед **{len(search_index)}** з {len(index)} чанків")

    if source != "faq":
        with st.expander(f"Як нарізано текст ({n_chunks})", icon=":material/content_cut:"):
            for c in index:
                if c["meta"]["source"] == "long_text.txt":
                    st.markdown(f"**{c['meta']['section']}** · {len(c['text'])} симв.")
                    st.caption(c["text"])
    st.caption(f"Генерація: {GEN_MODEL} · ембединги: {EMBED_MODEL}, {DIM}")

# ---------- чат ----------
st.title("Міні-RAG «Зоряний лист»")
st.caption("Відповідаю лише за документами видавництва. Змінюйте чанки в бічній панелі "
           "й перепитуйте — під відповіддю видно, що саме знайшов пошук.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m.get("found") is not None:
            show_found(m["found"], m["cfg"])
        st.markdown(m["content"])

prompt = st.chat_input("Поставте питання про доставку, повернення, редагування рукопису…",
                       submit_mode="disable")

if not st.session_state.messages:
    slot = st.empty()
    options = SUGGESTIONS["faq" if source == "faq" else "long"]
    picked = slot.pills("Спробуйте:", options, label_visibility="collapsed", key=f"sugg_{source}")
    if picked:
        prompt = picked
    if prompt:
        slot.empty()

if prompt:
    st.session_state.messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    base = {"faq": "FAQ", "long": f"long_text, чанк {size}/{overlap}",
            "both": f"FAQ + long_text, чанк {size}/{overlap}"}[source]
    where = ", ".join(f_sources + f_sections)
    if where:
        base += f", фільтр: {where}"
    cfg = {"threshold": threshold, "label": f"{base}, top-k {top_k}, поріг {threshold:.2f}"}

    with st.chat_message("assistant"):
        found: list[dict] = []
        try:
            with st.spinner("Шукаю…"):
                top = search_all(prompt, search_index, top_k)   # pre-filtering, як where у mini_rag
                found = [{"score": s, "text": c["text"], **c["meta"]} for s, c in top]
                hits = [(s, c) for s, c in top if s > threshold]
            show_found(found, cfg)
            if hits:
                with st.spinner("Формую відповідь…"):
                    answer = ask(prompt, index, hits=hits)
            else:   # як у mini_rag.py: нічого релевантного — LLM не викликаємо
                answer = NO_ANSWER
        except Exception as e:
            answer = f"⚠ Помилка Gemini API: {e}"
        st.markdown(answer)
    st.session_state.messages.append({"id": uuid.uuid4().hex, "role": "assistant",
                                      "content": answer, "found": found, "cfg": cfg})
    st.rerun()
