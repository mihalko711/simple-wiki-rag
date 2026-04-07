from typing import List, Dict, Any, Optional
from llm.llm_service import LLMService
from database.vector_store import VectorStore
from embedder.embedder_service import EmbedderServiceBase


class RAGEngine:
    """Движок RAG — оркестрация поиска и генерации."""

    SYSTEM_PROMPT = (
        "Ты — ассистент, который отвечает на вопросы исключительно на основе предоставленного контекста. "
        "Если в контексте нет достаточной информации для ответа, так и скажи: "
        "\"Не могу ответить на поставленный вопрос в связи с недостатком информации!\" "
        "Не придумывай факты. Ссылайся на источники, если это уместно."
    )

    def __init__(
        self,
        vector_store: VectorStore,
        llm_service: LLMService,
        embedder_service: EmbedderServiceBase,
        top_k: int = 5,
        max_context_chunks: int = 3,
    ):
        """
        Инициализация RAG-движка.

        Args:
            vector_store: Хранилище векторных представлений
            llm_service: Сервис для работы с LLM
            embedder_service: Сервис для получения эмбеддингов
            top_k: Сколько результатов возвращать из поиска
            max_context_chunks: Максимальное количество чанков для включения в контекст
        """
        self.vector_store = vector_store
        self.llm = llm_service
        self.embedder = embedder_service
        self.top_k = top_k
        self.max_context_chunks = max_context_chunks

    def _build_context(self, search_results: List[Dict[str, Any]]) -> str:
        """
        Сформировать текстовый контекст из результатов поиска.

        Args:
            search_results: Список результатов поиска с полями 'text', 'metadata', 'distance'

        Returns:
            Строка с контекстом для промпта
        """
        context_parts = []
        for i, result in enumerate(search_results[: self.max_context_chunks], 1):
            title = result.get("metadata", {}).get("title", "Без заголовка")
            text = result["text"]
            context_parts.append(f"[Источник {i}: {title}]\n{text}")

        return "\n\n---\n\n".join(context_parts)

    def _build_messages(self, query: str, context: str) -> List[Dict[str, str]]:
        """
        Сформировать сообщения для LLM в формате ChatML.

        Args:
            query: Запрос пользователя
            context: Сформированный контекст

        Returns:
            Список сообщений для LLM
        """
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"Контекст:\n{context}"
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": query},
        ]

    def answer(self, query: str) -> Dict[str, Any]:
        """
        Ответить на вопрос с использованием RAG.

        Args:
            query: Запрос пользователя

        Returns:
            Словарь с полями:
                - 'answer': текст ответа
                - 'sources': список источников (метаданные найденных чанков)
                - 'context': использованный контекст (для отладки)
        """
        # 1. Получаем эмбеддинг запроса с префиксом для E5
        query_embedding = self.embedder.encode_queries([query])[0]

        # 2. Поиск в векторном хранилище
        search_results = self.vector_store.search(query_embedding, k=self.top_k)

        if not search_results:
            print(search_results)
            return {
                "answer": "В предоставленном контексте нет информации для ответа на этот вопрос.",
                "sources": [],
                "context": "",
            }

        # 3. Формируем контекст
        context = self._build_context(search_results)

        # 4. Формируем сообщения
        messages = self._build_messages(query, context)

        # 5. Генерируем ответ
        answer = self.llm.generate(messages)

        # 6. Возвращаем результат с источниками
        sources = [
            {
                "title": r.get("metadata", {}).get("title", "Без заголовка"),
                "distance": float(r.get("distance", 0)),
            }
            for r in search_results[: self.max_context_chunks]
        ]

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
        }
