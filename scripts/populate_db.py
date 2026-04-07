#!/usr/bin/env python3
"""Скрипт для заполнения БД данными из датасета wikimedia/wikipedia."""

import sys
import os

# Добавляем src в путь
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from datasets import load_dataset

from database.vector_store import (
    VectorStore,
    DatabaseManager,
    IndexManager,
    BatchProcessor,
)
from embedder.embedder_service import E5SmallEmbedderServiceST


DB_PATH = "data/chunks.db"
INDEX_PATH = "data/vector_db.faiss"
EMBEDDING_DIM = 384  # multilingual-e5-small
NUM_ARTICLES = 100


def main():
    print("🔄 Загрузка датасета wikimedia/wikipedia (streaming)...")
    dataset = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)

    # Подготовка статей (берём первые NUM_ARTICLES)
    articles = []
    for i, item in enumerate(dataset):
        if i >= NUM_ARTICLES:
            break
        title = item.get("title", "")
        text = item.get("text", "")
        if title and text:
            articles.append((title, text))

    print(f"✅ Отфильтровано {len(articles)} статей с заголовком и текстом")

    if not articles:
        print("❌ Нет статей для обработки")
        return

    # Инициализация компонентов
    print("🔄 Инициализация компонентов...")

    print("  ├─ Загрузка эмбеддера...")
    embedder = E5SmallEmbedderServiceST()

    print("  ├─ Подключение к БД...")
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    db_manager = DatabaseManager(DB_PATH)
    index_manager = IndexManager(INDEX_PATH, dim=EMBEDDING_DIM)
    vector_store = VectorStore(db_manager, index_manager)

    # Обработка
    print("  └─ Создание BatchProcessor...")
    processor = BatchProcessor(
        embedding_service=embedder,
        vector_store=vector_store,
        batch_size=32,
        chunk_size=512,
        chunk_overlap=50,
    )

    print(f"\n🚀 Обработка {len(articles)} статей...")
    total_processed = processor.process_articles(articles)
    print(f"✅ Обработано {total_processed} чанков")

    # Сохранение
    vector_store.save()
    db_manager.close()

    print(f"\n💾 Данные сохранены:")
    print(f"   БД: {DB_PATH}")
    print(f"   Индекс: {INDEX_PATH}")


if __name__ == "__main__":
    main()
