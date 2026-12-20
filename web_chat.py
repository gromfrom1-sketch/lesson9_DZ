"""
Веб-чат для міні-RAG (ДЗ 9) з регуляцією чанків.

Той самий конвеєр, що й у mini_rag.py: питання → вектор → top-k → поріг →
промпт → відповідь з джерелами. У бічній панелі можна вибрати базу і
документ, спосіб нарізки (символи, абзаци, статті), розмір чанка,
перекриття, top-k, поріг і фільтр за метаданими. Під кожною відповіддю
видно знайдені чанки зі scores і налаштування, з якими її отримано.

Запуск:
    .venv\\Scripts\\streamlit run web_chat.py
"""

import re
import uuid
from pathlib import Path

import streamlit as st

from chunk_experiment import split_text
from knowledge_base import KNOWLEDGE_BASE
from mini_rag import DIM, EMBED_MODEL, GEN_MODEL, NO_ANSWER, THRESHOLD, TOP_K, ask, embed

st.set_page_config(page_title="Міні-RAG «Зоряний лист»", page_icon=":material/auto_stories:")

HERE = Path(__file__).parent
DOCS = ["long_text.txt", "pravyla_klubu.txt"]   # документи для своєї нарізки

SOURCES = {
    "faq": "FAQ (12 готових чанків)",
    "long": "Документ (своя нарізка)",
    "both": "Обидва",
}

STRATEGIES = {
    "chars": "Символи",
    "paragraphs": "Абзаци",
    "articles": "Статті",
}

SUGGESTIONS = {
    "long_text.txt": ["Скільки триває кожен етап редагування рукопису?",
                      "Коли друкують додатковий наклад книжки?",
                      "Що буде, якщо я затягну з доопрацюванням тексту?"],
    "pravyla_klubu.txt": ["Яку знижку мають учасники клубу на обрану книжку?",
                          "Що буде, якщо тричі не прийти на зустріч?",
                          "Скільки зберігається запис зустрічі?"],
    "faq": ["Скільки днів іде доставка паперової книжки?",
            "Чи можна повернути електронну книжку?",
            "Який зараз курс долара?"],
}

# заголовок статті: «Стаття 5», «Розділ II», або markdown-заголовок «# …»
HEADING = re.compile(r"^[ \t]*(?:Стаття\s+\d+|Розділ\s+[IVXLC\d]+|#{1,6}\s+\S)", re.M | re.I)


# ---------- способи нарізки: кожен повертає [(назва розділу, текст), ...] ----------

def chunk_chars(text: str, size: int, overlap: int) -> list[tuple[str, str]]:
    chunks = split_text(text, size, overlap)   # той самий спосіб, що в chunk_experiment.py
    return [(f"фрагмент {i}/{len(chunks)}", t) for i, t in enumerate(chunks, 1)]


def chunk_paragraphs(text: str, size: int) -> list[tuple[str, str]]:
    """Ріже по порожніх рядках; сусідні короткі абзаци склеює, поки чанк не перевищить size.
    Абзац, довший за size, лишається цілим — абзаци ніколи не розрізаються посередині."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur, first = [], [], 1
    for i, p in enumerate(paras, 1):
        if cur and len("\n\n".join(cur + [p])) > size:
            chunks.append((cur, first, i - 1))
            cur, first = [], i
        cur.append(p)
    if cur:
        chunks.append((cur, first, len(paras)))
    return [(f"абзац {a}" if a == b else f"абзаци {a}–{b}", "\n\n".join(c)) for c, a, b in chunks]


def chunk_articles(text: str, size: int, overlap: int) -> list[tuple[str, str]]:
    """Ріже по заголовках статей. Стаття, довша за size, ділиться на частини з перекриттям,
    і кожна частина починається з заголовка статті, щоб не втратити, звідки вона."""
    starts = [m.start() for m in HEADING.finditer(text)]
    parts = []
    intro = text[:starts[0] if starts else len(text)].strip()
    if intro:
        parts.append(("вступ" if starts else "без заголовків", intro))
    for a, b in zip(starts, starts[1:] + [len(text)]):
        body = text[a:b].strip()
        parts.append((body.splitlines()[0].strip().rstrip(".")[:60], body))

    chunks = []
    for title, body in parts:
        if len(body) <= size:
            chunks.append((title, body))
            continue
        pieces = split_text(body, size, overlap)
        for j, piece in enumerate(pieces, 1):
            if j > 1 and title not in ("вступ", "без заголовків"):
                piece = f"{title} (продовження)\n{piece}"
            chunks.append((f"{title} (ч. {j}/{len(pieces)})", piece))
    return chunks


def make_chunks(text: str, strategy: str, size: int, overlap: int) -> list[tuple[str, str]]:
    if strategy == "paragraphs":
        return chunk_paragraphs(text, size)
    if strategy == "articles":
        return chunk_articles(text, size, overlap)
    return chunk_chars(text, size, overlap)


# ---------- індекси (кешуються: однакові налаштування не векторизуються вдруге) ----------

@st.cache_data(show_spinner="Векторизую FAQ…")
def faq_index() -> list[dict]:
    vectors = embed([c["text"] for c in KNOWLEDGE_BASE], "RETRIEVAL_DOCUMENT")
    return [{**c, "vector": v} for c, v in zip(KNOWLEDGE_BASE, vectors)]


@st.cache_data(show_spinner="Нарізаю й векторизую документ…", max_entries=30)
def doc_index(name: str, text: str, strategy: str, size: int, overlap: int) -> list[dict]:
    chunks = make_chunks(text, strategy, size, overlap)
    vectors = []
    for i in range(0, len(chunks), 100):   # API приймає до 100 текстів за раз
        vectors.extend(embed([t for _, t in chunks[i:i + 100]], "RETRIEVAL_DOCUMENT"))
    return [{"text": t, "vector": v,
             # fragment — назва розділу службова («фрагмент 3/7»), у фільтр розділів її не показуємо
             "meta": {"source": name, "section": sec, "fragment": strategy != "articles"}}
            for (sec, t), v in zip(chunks, vectors)]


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


def pick(label: str, key: str, options: list[str], help: str) -> list[str]:
    """Мультивибір, який сам прибирає значення, що зникли з options (змінили базу)."""
    if key in st.session_state:
        st.session_state[key] = [v for v in st.session_state[key] if v in options]
    return st.multiselect(label, options, key=key, placeholder="усі", help=help)


def preset(size: int, overlap: int) -> None:
    """Кнопки A/B з кроку 7: символи, заданий розмір і перекриття."""
    st.session_state.update(strategy="chars", size=size, overlap=overlap,
                            overlap_ver=st.session_state.overlap_ver + 1)   # новий повзунок з новим value


def read_upload(file) -> str:
    data = file.getvalue()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1251")


# ---------- стан ----------
st.session_state.setdefault("messages", [])
# початкові значення (кнопки A/B і підрізання перекриття змінюють їх через session_state)
for key, value in {"size": 800, "overlap": 100, "top_k": TOP_K, "threshold": THRESHOLD,
                   "strategy": "chars", "overlap_ver": 0}.items():
    st.session_state.setdefault(key, value)

# ---------- бічна панель ----------
with st.sidebar:
    st.button("Новий діалог", icon=":material/edit_square:", width="stretch",
              on_click=lambda: st.session_state.update(messages=[]))

    st.subheader("База знань")
    source = st.segmented_control("Де шукати", list(SOURCES), default="both", required=True,
                                  format_func=SOURCES.get, key="source")

    st.subheader("Документ і нарізка")
    disabled = source == "faq"
    doc_name = st.selectbox("Документ", DOCS, key="doc", disabled=disabled)
    upload = st.file_uploader("Або свій файл", type=["txt", "md"], disabled=disabled,
                              help="Текст у UTF-8 або Windows-1251. Статті шукаються за заголовками "
                                   "«Стаття N», «Розділ …» або «# …».")
    if upload is not None:
        doc_name, doc_text = upload.name, read_upload(upload)
    else:
        doc_text = (HERE / doc_name).read_text(encoding="utf-8")

    strategy = st.segmented_control("Різати по", list(STRATEGIES), required=True,
                                    format_func=STRATEGIES.get, key="strategy", disabled=disabled)
    size_help = {
        "chars": "Рівні шматки по стільки символів. 200 — варіант A з кроку 7, 800 — варіант B.",
        "paragraphs": "Сусідні абзаци склеюються, поки чанк не перевищить цей розмір. "
                      "Довгий абзац лишається цілим.",
        "articles": "Стаття, довша за цей розмір, ділиться на частини з перекриттям.",
    }[strategy]
    size = st.slider("Розмір чанка, символів" if strategy == "chars" else "Макс. розмір чанка, символів",
                     100, 2000, step=50, key="size", disabled=disabled, help=size_help)
    # Максимум повзунка залежить від розміру, а зі зміною максимуму Streamlit створює новий
    # віджет і скидає його на 0. Тому значення зберігаємо окремо в "overlap" і передаємо як value.
    overlap = st.slider("Перекриття, символів", 0, size // 2,
                        value=min(st.session_state.overlap, size // 2), step=10, key=f"_overlap_w{st.session_state.overlap_ver}",
                        disabled=disabled or strategy == "paragraphs",
                        on_change=lambda k: st.session_state.update(overlap=st.session_state[k]),
                        args=(f"_overlap_w{st.session_state.overlap_ver}",),
                        help="Скільки символів кінця чанка повторюється на початку наступного. "
                             "Для абзаців не використовується; для статей — лише в довгих статтях.")
    chunks_preview = make_chunks(doc_text, strategy, size, overlap)
    st.caption(f"{len(doc_text)} символів → **{len(chunks_preview)}** чанків")
    if strategy == "articles" and not HEADING.search(doc_text) and not disabled:
        st.warning("У тексті немає заголовків «Стаття N» / «Розділ …» / «# …» — "
                   "він ріжеться як одна велика стаття.", icon=":material/info:")
    with st.container(horizontal=True):
        st.button("A: 200 / 0", type="tertiary", disabled=disabled, on_click=preset, args=(200, 0))
        st.button("B: 800 / 100", type="tertiary", disabled=disabled, on_click=preset, args=(800, 100))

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
        index += doc_index(doc_name, doc_text, strategy, size, overlap)
except Exception as e:   # ключ / ліміт / мережа
    st.error(f"Не вдалося векторизувати базу: {e}", title="Помилка Gemini API")
    st.stop()

with st.sidebar:
    st.subheader("Фільтр за метаданими")
    all_sources = list(dict.fromkeys(c["meta"]["source"] for c in index))
    f_sources = pick("Документ (source)", "f_sources", all_sources,
                     "Шукати лише в чанках із цих документів. Порожньо — у всіх.")
    in_sources = [c for c in index if not f_sources or c["meta"]["source"] in f_sources]
    all_sections = list(dict.fromkeys(c["meta"]["section"] for c in in_sources
                                      if not c["meta"].get("fragment")))
    f_sections = pick("Розділ (section)", "f_sections", all_sections,
                      "Звузити до конкретних розділів FAQ або статей документа. Порожньо — усі.")
    search_index = [c for c in in_sources if not f_sections or c["meta"]["section"] in f_sections]
    if f_sources or f_sections:
        st.caption(f"Пошук серед **{len(search_index)}** з {len(index)} чанків")

    if source != "faq":
        with st.expander(f"Як нарізано документ ({len(chunks_preview)})", icon=":material/content_cut:"):
            for sec, text in chunks_preview:
                st.markdown(f"**{sec}** · {len(text)} симв.")
                st.caption(text)
    st.caption(f"Генерація: {GEN_MODEL} · ембединги: {EMBED_MODEL}, {DIM}")

# ---------- чат ----------
st.title("Міні-RAG «Зоряний лист»")
st.caption("Відповідаю лише за документами видавництва. Змінюйте нарізку в бічній панелі "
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
    options = SUGGESTIONS["faq"] if source == "faq" else SUGGESTIONS.get(doc_name, SUGGESTIONS["faq"])
    picked = slot.pills("Спробуйте:", options, label_visibility="collapsed",
                        key=f"sugg_{source}_{doc_name}")
    if picked:
        prompt = picked
    if prompt:
        slot.empty()

if prompt:
    st.session_state.messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    cut = {"chars": f"символи {size}/{overlap}", "paragraphs": f"абзаци ≤{size}",
           "articles": f"статті ≤{size}/{overlap}"}[strategy]
    base = {"faq": "FAQ", "long": f"{doc_name}, {cut}", "both": f"FAQ + {doc_name}, {cut}"}[source]
    where = ", ".join(f_sources + f_sections)
    if where:
        base += f", фільтр: {where}"
    cfg = {"threshold": threshold, "label": f"{base}, top-k {top_k}, поріг {threshold:.2f}"}

    with st.chat_message("assistant"):
        found: list[dict] = []
        try:
            with st.spinner("Шукаю…"):
                top = search_all(prompt, search_index, top_k)   # pre-filtering, як where у mini_rag
                found = [{"score": s, "text": c["text"], "source": c["meta"]["source"],
                          "section": c["meta"]["section"]} for s, c in top]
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
