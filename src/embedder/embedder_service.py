from typing import List
from sentence_transformers import SentenceTransformer
from abc import ABC, abstractmethod

class EmbedderServiceBase(ABC):
    @abstractmethod
    def encode(self, text: List[str]):
        pass

class E5SmallEmbedderServiceST(EmbedderServiceBase):
    def __init__(self):
        self.model = SentenceTransformer('intfloat/multilingual-e5-small')
        
    def encode(self, texts: List[str]):
        return self.model.encode(texts)