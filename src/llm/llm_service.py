from llama_cpp import Llama
from typing import List, Dict, Any, Optional


class LLMService:
    """Сервис для работы с LLM через llama-cpp-python."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 2048,
        n_gpu_layers: int = 0,
        temperature: float = 0.1,
        top_p: float = 0.95,
        max_tokens: int = 512,
    ):
        """
        Инициализация LLM сервиса.

        Args:
            model_path: Путь к GGUF файлу модели
            n_ctx: Размер контекста (количество токенов)
            n_gpu_layers: Количество слоёв для оффлоада на GPU (0 = CPU)
            temperature: Температура генерации (0 = детерминировано, 1 = креативно)
            top_p: Top-p sampling для контроля разнообразия
            max_tokens: Максимальное количество токенов в ответе
        """
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Сгенерировать ответ на основе списка сообщений (ChatML формат).

        Args:
            messages: Список сообщений в формате
                      [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
            temperature: Переопределение температуры (опционально)
            top_p: Переопределение top_p (опционально)
            max_tokens: Переопределение макс. токенов (опционально)

        Returns:
            Сгенерированный текст ответа
        """
        response = self.model.create_chat_completion(
            messages=messages,
            temperature=temperature if temperature is not None else self.temperature,
            top_p=top_p if top_p is not None else self.top_p,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
        )

        return response["choices"][0]["message"]["content"]

    def generate_simple(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Упрощённый метод генерации с одним промптом.

        Args:
            prompt: Текст запроса пользователя
            system_prompt: Системная инструкция (опционально)
            temperature: Переопределение температуры (опционально)
            top_p: Переопределение top_p (опционально)
            max_tokens: Переопределение макс. токенов (опционально)

        Returns:
            Сгенерированный текст ответа
        """
        messages: List[Dict[str, str]] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        return self.generate(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
