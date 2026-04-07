# simple-wiki-rag — Статус проекта

## ✅ Реализовано

### Этап 1: LLM Service
- **Файл:** `src/llm/llm_service.py`
- **Класс:** `LLMService`
- **Методы:**
  - `__init__(model_path, n_ctx, n_gpu_layers, temperature, top_p, max_tokens)` — загрузка GGUF модели через `llama_cpp.Llama`
  - `generate(messages)` — чат-комплишн в формате ChatML
  - `generate_simple(prompt, system_prompt)` — упрощённый вызов с одним промптом
- **Модель:** `qwen2.5-1.5b-instruct-q4_k_m.gguf`

### Этап 2: RAG Pipeline
- **Файл:** `src/rag_engine.py`
- **Класс:** `RAGEngine`
- **Зависимости:** `VectorStore`, `LLMService`, `EmbedderServiceBase`
- **Метод:** `answer(query)` — полный цикл:
  1. Эмбеддинг запроса через `embedder_service`
  2. Поиск в `VectorStore`
  3. Формирование контекста с источниками
  4. Системный промпт + контекст + запрос → ChatML
  5. Генерация через `LLMService`
  6. Возврат `{"answer", "sources", "context"}`

### Этап 3: CLI-инструмент
- **Файл:** `scripts/cli_chat.py`
- **Возможности:**
  - Инициализация всех компонентов
  - Бесконечный цикл диалога
  - Вывод ответа + источников (title, distance)
  - Аргументы: `--db-path`, `--index-path`, `--model-path`, `--top-k`, `--max-context`
- **Запуск:** `python scripts/cli_chat.py`

---

## ❌ Не реализовано (отложено)

### Этап 4: Оптимизация (Prompt Engineering & Tuning)
- Настройка системного промпта
- Подбор `temperature`, `top_p`
- Эксперименты с `chunk_size`

### Этап 5: UI (Streamlit)
- `app.py` с чат-интерфейсом через Streamlit

---

## 🚀 Как начать

### Запуск CLI
```bash
python scripts/cli_chat.py
```

### С кастомными путями
```bash
python scripts/cli_chat.py \
  --db-path data/chunks.db \
  --index-path notebooks/vector_db.faiss \
  --model-path models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --top-k 5 \
  --max-context 3
```

### Что проверить перед запуском
1. Модель лежит в `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`
2. FAISS-индекс существует: `notebooks/vector_db.faiss`
3. SQLite база: `data/chunks.db` (или указать свою)
4. Установлены зависимости: `llama-cpp-python`, `sentence-transformers`, `faiss-cpu`, `langchain-text-splitters`

---

## 📁 Структура проекта

```
simple-wiki-rag/
├── src/
│   ├── database/
│   │   └── vector_store.py       # DatabaseManager, IndexManager, VectorStore, BatchProcessor
│   ├── embedder/
│   │   └── embedder_service.py   # EmbedderServiceBase, E5SmallEmbedderServiceST
│   ├── llm/
│   │   └── llm_service.py        # LLMService
│   └── rag_engine.py             # RAGEngine
├── scripts/
│   └── cli_chat.py               # CLI для отладки
├── notebooks/
│   ├── wikimedia_dataset.ipynb   # Работа с датасетом
│   ├── model_try.ipynb           # Тест LLM
│   └── vector_db.faiss           # Сохранённый индекс
├── models/                       # GGUF модели
├── data/                         # SQLite базы
└── tests/
    └── test_vector_store.py      # Тесты vector_store
```
