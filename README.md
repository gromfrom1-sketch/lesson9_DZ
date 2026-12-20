# ДЗ 9. Міні-RAG на Gemini API — видавництво «Зоряний лист»

RAG-асистент відповідає на питання клієнтів вигаданого видавництва лише за його FAQ і цитує джерела. Відповідь з бази не вигадується. Якщо релевантних фрагментів немає, асистент відповідає відмовою і навіть не викликає LLM.

## Файли

| Файл | Що це |
|---|---|
| `knowledge_base.py` | база знань: 12 чанків з метаданими `source` і `section` |
| `mini_rag.py` | конвеєр: векторизація → індекс → пошук із порогом → промпт → відповідь; 6 тестових питань і пошук із фільтром за метаданими |
| `rag_log.txt` | лог тестового запуску: знайдені чанки зі scores і відповіді |
| `long_text.txt`, `chunk_experiment.py`, `chunk_log.txt` | крок 7: експеримент із розміром чанка (200 vs 800 символів) |
| `web_chat.py` | веб-чат (Streamlit): база FAQ і/або документ зі своєю нарізкою — по символах, абзацах або статтях; розмір чанка, перекриття, top-k, поріг, фільтр за метаданими (source, section); можна завантажити свій .txt/.md; пресети A/B з кроку 7 |
| `pravyla_klubu.txt` | тестовий документ зі статтями (вигадані правила книжкового клубу) — для нарізки по статтях у веб-чаті |
| `report.md` | звіт: результати, розрізнення схожих тем, вибір порога, висновки |
| `requirements.txt`, `.env.example` | залежності та шаблон для ключа |

## Запуск

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env             # вписати свій GEMINI_API_KEY
.venv\Scripts\python knowledge_base.py   # перегляд бази, без API
.venv\Scripts\python mini_rag.py         # тести; вивід дублюється в rag_log.txt
.venv\Scripts\python chunk_experiment.py # крок 7; вивід дублюється в chunk_log.txt
.venv\Scripts\streamlit run web_chat.py   # веб-чат з регулюванням чанків
```

Моделі: `gemini-embedding-001` (768 вимірів) для пошуку і `gemini-3.5-flash-lite` для відповідей.
