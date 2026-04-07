import pytest
import sqlite3
import numpy as np
import os
import tempfile
from typing import List

from src.database.vector_store import (
    DatabaseManager,
    IndexManager,
    VectorStore,
    BatchProcessor,
    ChunkData,
)
from src.embedder.embedder_service import EmbedderServiceBase


class MockEmbedderService(EmbedderServiceBase):
    """Фейковый эмбеддер для тестов."""

    def __init__(self, dim: int = 4):
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        # Генерируем детерминированные векторы на основе текста
        embeddings = []
        for text in texts:
            # Простой хеш для детерминизма
            seed = sum(ord(c) for c in text) % 1000
            np.random.seed(seed)
            vec = np.random.rand(self.dim).astype('float32')
            # Нормализуем для косинусного сходства
            vec = vec / np.linalg.norm(vec)
            embeddings.append(vec)
        return np.array(embeddings)

    def encode_passages(self, texts: List[str]) -> np.ndarray:
        return self.encode(texts)

    def encode_queries(self, texts: List[str]) -> np.ndarray:
        return self.encode(texts)


@pytest.fixture
def temp_db():
    """Создать временную БД в памяти."""
    conn = sqlite3.connect(":memory:")
    yield conn
    conn.close()


@pytest.fixture
def temp_index_path():
    """Создать временный путь для индекса FAISS."""
    fd, path = tempfile.mkstemp(suffix=".faiss")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.remove(path)


@pytest.fixture
def db_manager(temp_db):
    """Создать DatabaseManager."""
    return DatabaseManager.from_connection(temp_db)


@pytest.fixture
def index_manager(temp_index_path):
    """Создать IndexManager."""
    return IndexManager(temp_index_path, dim=4)


@pytest.fixture
def vector_store(db_manager, index_manager):
    """Создать VectorStore."""
    return VectorStore(db_manager, index_manager)


@pytest.fixture
def mock_embedder():
    """Создать мок-эмбеддер."""
    return MockEmbedderService(dim=4)


# ==================== DatabaseManager ====================


class TestDatabaseManager:
    def test_init_creates_table(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        cursor = temp_db.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'"
        )
        assert cursor.fetchone() is not None

    def test_add_texts_returns_ids(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        ids = db_manager.add_texts(["text1", "text2"])
        assert ids == [1, 2]

    def test_add_texts_with_metadata(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        metadata = [{"source": "wiki"}, {"source": "book"}]
        ids = db_manager.add_texts(["text1", "text2"], metadata)
        assert ids == [1, 2]

        rows = db_manager.get_chunks_by_ids(ids)
        import json
        assert json.loads(rows[0][1]) == {"source": "wiki"}

    def test_add_texts_default_metadata(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        ids = db_manager.add_texts(["text1"])
        rows = db_manager.get_chunks_by_ids(ids)
        import json
        assert json.loads(rows[0][1]) == {}

    def test_get_last_ids(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        db_manager.add_texts(["text1", "text2", "text3"])
        last_ids = db_manager.get_last_ids(2)
        assert last_ids == [2, 3]

    def test_get_chunks_by_ids(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        ids = db_manager.add_texts(["text1", "text2"])
        rows = db_manager.get_chunks_by_ids(ids)
        assert len(rows) == 2
        assert rows[0][0] == "text1"

    def test_get_chunks_by_ids_empty(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        rows = db_manager.get_chunks_by_ids([])
        assert rows == []

    def test_get_chunk_by_id(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        ids = db_manager.add_texts(["text1"])
        row = db_manager.get_chunk_by_id(ids[0])
        assert row[0] == "text1"

    def test_get_chunk_by_id_not_found(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        row = db_manager.get_chunk_by_id(999)
        assert row is None

    def test_context_manager(self, temp_db):
        with DatabaseManager.from_connection(temp_db) as db_manager:
            db_manager.add_texts(["text1"])
        # После exit соединение закрыто

    def test_add_texts_length_mismatch(self, temp_db):
        db_manager = DatabaseManager.from_connection(temp_db)
        with pytest.raises(ValueError):
            db_manager.add_texts(["text1", "text2"], [{"a": 1}])


# ==================== IndexManager ====================


class TestIndexManager:
    def test_init_creates_index(self, temp_index_path):
        index_manager = IndexManager(temp_index_path, dim=4)
        assert index_manager.index is not None
        assert index_manager.dim == 4

    def test_load_existing_index(self, temp_index_path):
        # Создаём и сохраняем индекс
        im1 = IndexManager(temp_index_path, dim=4)
        embeddings = np.array([[1, 0, 0, 0]], dtype='float32')
        im1.add_vectors(embeddings, [1])
        im1.save()

        # Загружаем существующий
        im2 = IndexManager(temp_index_path, dim=4)
        assert im2.index.ntotal == 1

    def test_add_vectors(self, temp_index_path):
        index_manager = IndexManager(temp_index_path, dim=4)
        embeddings = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype='float32')
        index_manager.add_vectors(embeddings, [10, 20])
        assert index_manager.index.ntotal == 2

    def test_add_vectors_empty(self, temp_index_path):
        index_manager = IndexManager(temp_index_path, dim=4)
        embeddings = np.array([], dtype='float32').reshape(0, 4)
        index_manager.add_vectors(embeddings, [])
        assert index_manager.index.ntotal == 0

    def test_add_vectors_length_mismatch(self, temp_index_path):
        index_manager = IndexManager(temp_index_path, dim=4)
        embeddings = np.array([[1, 0, 0, 0]], dtype='float32')
        with pytest.raises(ValueError):
            index_manager.add_vectors(embeddings, [1, 2])

    def test_save(self, temp_index_path):
        index_manager = IndexManager(temp_index_path, dim=4)
        embeddings = np.array([[1, 0, 0, 0]], dtype='float32')
        index_manager.add_vectors(embeddings, [1])
        index_manager.save()
        assert os.path.exists(temp_index_path)


# ==================== VectorStore ====================


class TestVectorStore:
    def test_add(self, vector_store):
        texts = ["text1", "text2"]
        embeddings = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype='float32')
        ids = vector_store.add(texts, embeddings)
        assert ids == [1, 2]
        assert vector_store.idx.index.ntotal == 2

    def test_add_with_metadata(self, vector_store):
        texts = ["text1"]
        embeddings = np.array([[1, 0, 0, 0]], dtype='float32')
        metadata = [{"source": "test"}]
        vector_store.add(texts, embeddings, metadata)
        results = vector_store.search(embeddings, k=1)
        assert results[0]["metadata"] == {"source": "test"}

    def test_add_length_mismatch(self, vector_store):
        texts = ["text1", "text2"]
        embeddings = np.array([[1, 0, 0, 0]], dtype='float32')
        with pytest.raises(ValueError):
            vector_store.add(texts, embeddings)

    def test_search_returns_results(self, vector_store):
        texts = ["apple", "banana"]
        embeddings = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype='float32'
        )
        vector_store.add(texts, embeddings)

        query = np.array([[0.9, 0.1, 0, 0]], dtype='float32')
        results = vector_store.search(query, k=2)

        assert len(results) == 2
        assert "text" in results[0]
        assert "metadata" in results[0]
        assert "distance" in results[0]

    def test_search_returns_empty(self, vector_store):
        query = np.array([[1, 0, 0, 0]], dtype='float32')
        results = vector_store.search(query, k=1)
        assert results == []

    def test_search_with_1d_query(self, vector_store):
        texts = ["test"]
        embeddings = np.array([[1, 0, 0, 0]], dtype='float32')
        vector_store.add(texts, embeddings)

        query = np.array([0.9, 0.1, 0, 0], dtype='float32')
        results = vector_store.search(query, k=1)
        assert len(results) == 1

    def test_save(self, vector_store, temp_index_path):
        texts = ["test"]
        embeddings = np.array([[1, 0, 0, 0]], dtype='float32')
        vector_store.add(texts, embeddings)
        vector_store.save()
        assert os.path.exists(temp_index_path)


# ==================== BatchProcessor ====================


class TestBatchProcessor:
    def test_split_article(self, vector_store, mock_embedder):
        processor = BatchProcessor(mock_embedder, vector_store, batch_size=2)
        chunks = processor._split_article("Title", "A" * 1000)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.title == "Title"
            assert chunk.metadata == {"title": "Title"}

    def test_process_articles(self, vector_store, mock_embedder):
        processor = BatchProcessor(mock_embedder, vector_store, batch_size=2)
        articles = [("Title1", "Text1"), ("Title2", "Text2")]
        count = processor.process_articles(articles)
        assert count > 0
        assert vector_store.idx.index.ntotal == count

    def test_process_articles_batching(self, vector_store, mock_embedder):
        processor = BatchProcessor(mock_embedder, vector_store, batch_size=1)
        articles = [("Title1", "Short text")]
        count = processor.process_articles(articles)
        # Убедиться, что батчинг работает
        assert count >= 1


# ==================== ChunkData ====================


class TestChunkData:
    def test_init_default(self):
        chunk = ChunkData(text="test")
        assert chunk.text == "test"
        assert chunk.title == ""
        assert chunk.metadata == {}

    def test_init_with_params(self):
        chunk = ChunkData(text="test", title="MyTitle", metadata={"key": "value"})
        assert chunk.text == "test"
        assert chunk.title == "MyTitle"
        assert chunk.metadata == {"key": "value"}
