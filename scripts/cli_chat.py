#!/usr/bin/env python3
"""CLI-инструмент для отладки RAG-системы."""

import sys
import os
import argparse

# Добавляем src в путь для импортов
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from database.vector_store import VectorStore, DatabaseManager, IndexManager
from embedder.embedder_service import E5SmallEmbedderServiceST
from llm.llm_service import LLMService
from rag_engine import RAGEngine


def init_rag_engine(
    db_path: str,
    index_path: str,
    model_path: str,
    top_k: int = 5,
    max_context_chunks: int = 3,
) -> RAGEngine:
    """Инициализировать все компоненты RAG-системы."""
    print("🔄 Инициализация компонентов...")

    # Embedder
    print("  ├─ Загрузка эмбеддера...")
    embedder = E5SmallEmbedderServiceST()

    # VectorStore
    print("  ├─ Подключение к базе данных...")
    db_manager = DatabaseManager(db_path)
    index_manager = IndexManager(index_path, dim=384)  # multilingual-e5-small → 384
    vector_store = VectorStore(db_manager, index_manager)

    # LLM
    print("  ├─ Загрузка LLM...")
    llm = LLMService(model_path=model_path)

    # RAG Engine
    print("  └─ Создание RAG-движка...")
    engine = RAGEngine(
        vector_store=vector_store,
        llm_service=llm,
        embedder_service=embedder,
        top_k=top_k,
        max_context_chunks=max_context_chunks,
    )

    print("✅ Готово!\n")
    return engine


def main():
    parser = argparse.ArgumentParser(description="RAG CLI — отладка системы")
    parser.add_argument(
        "--db-path",
        default="data/chunks.db",
        help="Путь к SQLite базе данных",
    )
    parser.add_argument(
        "--index-path",
        default="notebooks/vector_db.faiss",
        help="Путь к FAISS индексу",
    )
    parser.add_argument(
        "--model-path",
        default="models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        help="Путь к GGUF модели",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Количество результатов поиска")
    parser.add_argument(
        "--max-context", type=int, default=5, help="Макс. чанков в контексте"
    )

    args = parser.parse_args()

    # Инициализация
    engine = init_rag_engine(
        db_path=args.db_path,
        index_path=args.index_path,
        model_path=args.model_path,
        top_k=args.top_k,
        max_context_chunks=args.max_context,
    )

    # Цикл диалога
    print("=" * 60)
    print("RAG CLI — введите вопрос или 'exit'/'quit' для выхода")
    print("=" * 60)

    while True:
        try:
            query = input("\n❓ Вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Выход.")
            break

        if query.lower() in ("exit", "quit", "выход"):
            print("👋 Выход.")
            break

        if not query:
            continue

        print("\n⏳ Генерация ответа...")
        result = engine.answer(query)

        # Вывод ответа
        print("\n" + "=" * 60)
        print("🤖 Ответ:")
        print("=" * 60)
        print(result["answer"])

        # Вывод источников (debug info)
        if result["sources"]:
            print("\n📚 Источники:")
            for i, src in enumerate(result["sources"], 1):
                print(f"  {i}. {src['title']} (distance: {src['distance']:.4f})")
        else:
            print("\n⚠️  Источники не найдены.")


if __name__ == "__main__":
    main()
