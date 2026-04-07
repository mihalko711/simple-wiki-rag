# Саммари проекта `simple-wiki-rag`

## Структура проекта

### `src/` — Исходный код

#### `src/embedder/embedder_service.py` — Сервис эмбеддингов
- `EmbedderServiceBase` — абстрактный базовый класс с методом `encode`
- `E5SmallEmbedderServiceST` — реализация на базе `sentence-transformers` с моделью `intfloat/multilingual-e5-small`

#### `src/database/vector_store.py` — Хранилище векторных представлений
- `DatabaseManager` — менеджер SQLite БД (таблица `chunks` с полями `id`, `text`, `metadata`)
- `IndexManager` — менеджер FAISS индекса (`IndexIDMap` + `IndexFlatIP`)
- `VectorStore` — обёртка, объединяющая БД и FAISS для добавления/поиска
- `ChunkData` — структура данных для чанка текста (`text`, `title`, `metadata`)
- `BatchProcessor` — обработчик статей: разбиение на чанки (`RecursiveCharacterTextSplitter`), батчинг, эмбеддинг, сохранение

#### `__init__.py` файлы
- `src/__init__.py`, `src/database/__init__.py`, `src/embedder/__init__.py` — пустые

---

### `tests/` — Тесты

#### `tests/test_vector_store.py` — pytest-тесты для всех компонентов `vector_store.py`
- `TestDatabaseManager` — тесты CRUD-операций с SQLite
- `TestIndexManager` — тесты FAISS индекса (создание, добавление, сохранение)
- `TestVectorStore` — интеграционные тесты добавления/поиска
- `TestBatchProcessor` — тесты разбиения статей и батчинга
- `TestChunkData` — тесты структуры данных
- Используется `MockEmbedderService` с детерминированными векторами

---

### `notebooks/` — Jupyter-ноутбуки

#### `wikimedia_dataset.ipynb`
- Загрузка стримингового датасета `wikimedia/wikipedia` (русская Википедия)
- Две реализации эмбеддера: через `AutoModel` (transformers) и `SentenceTransformer`
- Тестирование одиночных и батч-эмбеддингов
- Анализ длин статей (100 примеров, длины от 116 до 156427 символов)

#### `model_try.ipynb`
- Загрузка квантованной модели `qwen2.5-1.5b-instruct` (GGUF, llama.cpp, Q4_K_M)
- Генерация ответов через llama-cpp-python

#### `vector_db.faiss`
- Сохранённый FAISS-индекс

---

### Корневые файлы

- **`pyproject.toml`** — пакет `wiki_rag` v0.1.0, build backend: setuptools
- **`README.md`** — пустой (только заголовок `# simple-wiki-rag`)
- **`.gitignore`**, **`LICENSE`** — стандартные файлы

---

## Технологии

| Компонент | Технология |
|-----------|------------|
| Эмбеддинги | `sentence-transformers`, `intfloat/multilingual-e5-small` |
| Векторный поиск | FAISS (`IndexFlatIP` — inner product) |
| Хранение | SQLite + FAISS |
| Текст-сплиттер | `langchain_text_splitters.RecursiveCharacterTextSplitter` |
| LLM | `qwen2.5-1.5b-instruct` (GGUF через llama.cpp) |
| Датасет | `wikimedia/wikipedia` (русская Википедия, HuggingFace) |
