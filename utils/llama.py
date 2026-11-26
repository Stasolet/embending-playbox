"""Мини-клиент llama.cpp для игр с токенами, эмбеддингами и чанками.

Методы возвращают ответы сервера как TypedDict: форма ответа задокументирована,
IDE подсказывает поля, а mypy/pyright ловит опечатки в ключах.
"""
from typing import Any, TypedDict

import requests


class Usage(TypedDict):
    prompt_tokens: int
    total_tokens: int


class TokenizeResponse(TypedDict):
    tokens: list[int]


class DetokenizeResponse(TypedDict):
    content: str


class EmbeddingItem(TypedDict):
    embedding: list[float]
    index: int
    object: str


class EmbeddingsResponse(TypedDict):
    model: str
    object: str
    usage: Usage
    data: list[EmbeddingItem]


class Llama:
    def __init__(self, url: str = "http://podsos:8083", model: str = "Qwen3-Embedding"):
        self.url = url.rstrip("/")
        self.model = model
        self.metadata: dict = self.get("/v1/models", params={})["data"][0]["meta"]

    @property
    def context_size(self) -> int:
        """Окно контекста сервера (n_ctx), бюджет для батчей эмбеддингов."""
        return self.metadata["n_ctx"]

    @property
    def embedding_size(self) -> int:
        """Размер вектора эмбеддинга (n_embd)."""
        return self.metadata["n_embd"]

    def post(self, path: str, payload: dict) -> Any:
        r = requests.post(f"{self.url}{path}", json=payload, timeout=60)
        r.raise_for_status()
        return r.json()

    def get(self, path: str, params: dict) -> Any:
        r = requests.get(f"{self.url}{path}", params=params, timeout=60)
        r.raise_for_status()
        return r.json()

    def tokenize(self, text: str) -> TokenizeResponse:
        """Разбивает текст на id токенов."""
        return self.post("/tokenize", {"content": text})

    def detokenize(self, tokens: list[int]) -> DetokenizeResponse:
        """Собирает id токенов обратно в текст."""
        return self.post("/detokenize", {"tokens": tokens})

    def detokenize_each(self, tokens: list[int]) -> list[str]:
        """Декодирует каждый токен отдельно."""
        return [self.detokenize([t])["content"] for t in tokens]

    def embed(self, texts: str | list[str]) -> EmbeddingsResponse:
        """Эмбеддинги через OpenAI-совместимый /v1/embeddings."""
        return self.post("/v1/embeddings", {"input": texts, "model": self.model})

    def chunk_markdown(self, text: str, max_chars: int = 800, min_chars: int = 50) -> list[str]:
        """Режет Markdown по заголовкам ##, длинные секции дробит по параграфам."""
        lines = text.split("\n")
        sections, current = [], []
        for line in lines:
            if line.startswith("## ") and current:
                sections.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            sections.append("\n".join(current).strip())

        chunks = []
        for section in sections:
            if not section:
                continue
            if len(section) <= max_chars:
                chunks.append(section)
                continue
            buf = ""
            for paragraph in section.split("\n\n"):
                if len(buf) + len(paragraph) + 2 <= max_chars:
                    buf = f"{buf}\n\n{paragraph}" if buf else paragraph
                else:
                    if buf:
                        chunks.append(buf.strip())
                    buf = paragraph
            if buf:
                chunks.append(buf.strip())

        return [c for c in chunks if len(c) >= min_chars]
