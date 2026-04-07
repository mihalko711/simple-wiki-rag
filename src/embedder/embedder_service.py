from typing import List
from sentence_transformers import SentenceTransformer
from abc import ABC, abstractmethod


class EmbedderServiceBase(ABC):
    @abstractmethod
    def encode(self, text: List[str]):
        pass

    @abstractmethod
    def encode_passages(self, texts: List[str]):
        pass

    @abstractmethod
    def encode_queries(self, texts: List[str]):
        pass


class E5SmallEmbedderServiceST(EmbedderServiceBase):
    """Эмбеддер на основе intfloat/multilingual-e5-small.

    Модель E5 требует префиксы:
      - "passage: " для документов
      - "query: " для запросов
    """

    def __init__(self):
        self.model = SentenceTransformer('intfloat/multilingual-e5-small')

    def encode(self, texts: List[str]):
        """Обратный совместимый метод — кодирует тексты как есть."""
        return self.model.encode(texts)

    def encode_passages(self, texts: List[str]):
        """Кодировать документы с префиксом 'passage: '."""
        prefixed = [f"passage: {t}" for t in texts]
        return self.model.encode(prefixed)

    def encode_queries(self, texts: List[str]):
        """Кодировать запросы с префиксом 'query: '."""
        prefixed = [f"query: {t}" for t in texts]
        return self.model.encode(prefixed)