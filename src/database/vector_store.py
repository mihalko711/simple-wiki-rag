import sqlite3
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from embedder.embedder_service import EmbedderServiceBase

from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import faiss
import json


class VectorStore:
    """Хранилище векторных представлений с метаданными."""

    def __init__(self, db_manager: 'DatabaseManager', index_manager: 'IndexManager'):
        self.db = db_manager
        self.idx = index_manager

    def add(self, texts: List[str], embeddings: np.ndarray, metadata_list: Optional[List[Dict[str, Any]]] = None) -> List[int]:
        """
        Добавить тексты и их эмбеддинги в хранилище.

        Args:
            texts: Список текстов для добавления
            embeddings: Массив эмбеддингов shape (n, dim)
            metadata_list: Список метаданных для каждого текста

        Returns:
            Список ID добавленных записей
        """
        if len(texts) != len(embeddings):
            raise ValueError(f"Несовпадение количества текстов и эмбеддингов: {len(texts)} vs {len(embeddings)}")

        ids = self.db.add_texts(texts, metadata_list)
        self.idx.add_vectors(embeddings, ids)
        return ids

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """
        Поиск наиболее похожих векторов.

        Args:
            query_embedding: Вектор запроса shape (1, dim) или (dim,)
            k: Количество результатов для поиска

        Returns:
            Список словарей с полями 'text', 'metadata', 'distance'
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        distances, indices = self.idx.index.search(query_embedding, k)

        ids = indices[0].tolist()
        distances_list = distances[0].tolist()

        valid_ids = [(i, d) for i, d in zip(ids, distances_list) if i != -1]
        if not valid_ids:
            return []

        result_ids = [i for i, _ in valid_ids]
        result_distances = [d for _, d in valid_ids]

        rows = self.db.get_chunks_by_ids(result_ids)

        return [
            {"text": row[0], "metadata": json.loads(row[1]) if row[1] else {}, "distance": dist}
            for row, dist in zip(rows, result_distances)
        ]

    def save(self) -> None:
        """Сохранить индекс FAISS на диск."""
        self.idx.save()


class DatabaseManager:
    """Менеджер для работы с SQLite базой данных."""

    def __init__(self, db_path: str):
        """
        Инициализация менеджера базы данных.

        Args:
            db_path: Путь к файлу базы данных SQLite
        """
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.cur = self.conn.cursor()
        self._init_db()

    @classmethod
    def from_connection(cls, conn: sqlite3.Connection) -> 'DatabaseManager':
        """
        Создать DatabaseManager из существующего соединения.

        Args:
            conn: Существующее соединение SQLite

        Returns:
            Экземпляр DatabaseManager
        """
        instance = cls.__new__(cls)
        instance.conn = conn
        instance.cur = conn.cursor()
        instance._init_db()
        return instance

    def _init_db(self) -> None:
        """Инициализация схемы базы данных."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                metadata TEXT
            )
        """)
        self.conn.commit()

    def add_texts(self, texts: List[str], metadata_list: Optional[List[Dict[str, Any]]] = None) -> List[int]:
        """
        Добавить тексты в базу данных.

        Args:
            texts: Список текстов
            metadata_list: Список метаданных (словарей)

        Returns:
            Список ID добавленных записей
        """
        if metadata_list is None:
            metadata_list = [{} for _ in texts]

        if len(texts) != len(metadata_list):
            raise ValueError(f"Несовпадение количества текстов и метаданных: {len(texts)} vs {len(metadata_list)}")

        data = [(t, json.dumps(m)) for t, m in zip(texts, metadata_list)]

        self.cur.executemany(
            "INSERT INTO chunks (text, metadata) VALUES (?, ?)",
            data
        )
        self.conn.commit()

        return self.get_last_ids(len(texts))

    def get_last_ids(self, count: int) -> List[int]:
        """
        Вернуть ID последних добавленных записей.

        Args:
            count: Количество ID для возврата

        Returns:
            Список ID
        """
        last_id = self.cur.execute("SELECT last_insert_rowid()").fetchone()[0]
        return list(range(last_id - count + 1, last_id + 1))

    def get_chunks_by_ids(self, ids: List[int]) -> List[Tuple[str, str]]:
        """
        Получить тексты и метаданные по списку ID.

        Args:
            ids: Список ID записей

        Returns:
            Список кортежей (text, metadata)
        """
        if not ids:
            return []

        placeholders = ','.join(['?'] * len(ids))
        query = f"SELECT text, metadata FROM chunks WHERE id IN ({placeholders})"
        rows = self.cur.execute(query, ids).fetchall()
        return rows

    def get_chunk_by_id(self, chunk_id: int) -> Optional[Tuple[str, str]]:
        """
        Получить текст и метаданные по ID.

        Args:
            chunk_id: ID записи

        Returns:
            Кортеж (text, metadata) или None если не найдено
        """
        query = "SELECT text, metadata FROM chunks WHERE id = ?"
        row = self.cur.execute(query, (chunk_id,)).fetchone()
        return row

    def close(self) -> None:
        """Закрыть соединение с базой данных."""
        self.conn.close()

    def __enter__(self) -> 'DatabaseManager':
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class IndexManager:
    """Менеджер для работы с FAISS индексом."""

    def __init__(self, index_path: str, dim: int):
        """
        Инициализация менеджера индекса.

        Args:
            index_path: Путь к файлу индекса FAISS
            dim: Размерность векторов
        """
        self.path = index_path
        self.dim = dim
        self.index = self._load_or_create()

    def _load_or_create(self) -> faiss.Index:
        """Загрузить существующий индекс или создать новый."""
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            return faiss.read_index(self.path)
        return faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))

    def add_vectors(self, embeddings: np.ndarray, ids: List[int]) -> None:
        """
        Добавить векторы в индекс.

        Args:
            embeddings: Массив эмбеддингов shape (n, dim)
            ids: Список ID для каждого вектора
        """
        if len(embeddings) != len(ids):
            raise ValueError(f"Несовпадение количества эмбеддингов и ID: {len(embeddings)} vs {len(ids)}")

        if len(embeddings) == 0:
            return

        ids_array = np.array(ids, dtype='int64')
        embeddings_array = np.ascontiguousarray(embeddings, dtype='float32')

        self.index.add_with_ids(embeddings_array, ids_array)

    def save(self) -> None:
        """Сохранить индекс на диск."""
        faiss.write_index(self.index, self.path)

    def __del__(self) -> None:
        """Сохранить индекс при уничтожении объекта."""
        if hasattr(self, 'index') and hasattr(self, 'path'):
            try:
                self.save()
            except Exception:
                pass


class ChunkData:
    """Структура данных для чанка текста."""

    def __init__(self, text: str, title: str = "", metadata: Optional[Dict[str, Any]] = None):
        self.text = text
        self.title = title
        self.metadata = metadata or {}


class BatchProcessor:
    """Обработчик статей с батчингом для эффективной обработки."""

    def __init__(
        self,
        embedding_service: EmbedderServiceBase,
        vector_store: VectorStore,
        batch_size: int = 32,
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ):
        """
        Инициализация процессора.

        Args:
            embedding_service: Сервис для получения эмбеддингов
            vector_store: Хранилище для сохранения данных
            batch_size: Размер батча для обработки
            chunk_size: Размер чанка в символах
            chunk_overlap: Перекрытие между чанками
        """
        self.service = embedding_service
        self.store = vector_store
        self.batch_size = batch_size
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len
        )

    def _split_article(self, title: str, text: str) -> List[ChunkData]:
        """
        Разбить статью на чанки.

        Args:
            title: Заголовок статьи
            text: Текст статьи

        Returns:
            Список ChunkData
        """
        chunks = self.text_splitter.split_text(text)
        return [
            ChunkData(text=chunk, title=title, metadata={"title": title})
            for chunk in chunks
        ]

    def process_articles(self, articles: List[Tuple[str, str]]) -> int:
        """
        Обработать список статей.

        Args:
            articles: Список кортежей (title, text)

        Returns:
            Количество обработанных чанков
        """
        all_chunks: List[ChunkData] = []

        for title, text in articles:
            chunks = self._split_article(title, text)
            all_chunks.extend(chunks)

        total_processed = 0

        for i in range(0, len(all_chunks), self.batch_size):
            batch = all_chunks[i:i + self.batch_size]
            batch_texts = [chunk.text for chunk in batch]

            embeddings = self.service.encode_passages(batch_texts)
            embeddings_array = np.array(embeddings)

            metadata_list = [chunk.metadata for chunk in batch]

            self.store.add(batch_texts, embeddings_array, metadata_list)
            total_processed += len(batch)

        return total_processed
