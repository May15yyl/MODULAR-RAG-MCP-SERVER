"""Bailian text-embedding-v4 via its OpenAI-compatible HTTP endpoint."""
from __future__ import annotations

import os
from typing import Any

from src.providers.embedding.base_embedding import BaseEmbedding


class DashScopeEmbedding(BaseEmbedding):
    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    MAX_BATCH_SIZE = 10

    def __init__(self, settings: Any, api_key=None, base_url=None, **kwargs):
        config = settings.embedding
        self.model = config.model
        self.dimensions = config.dimensions
        if self.model != "text-embedding-v4":
            raise ValueError("This adapter supports text-embedding-v4 only")
        if self.dimensions not in (64, 128, 256, 512, 768, 1024, 1536, 2048):
            raise ValueError("Unsupported text-embedding-v4 dimensions")
        self.api_key = (api_key or config.api_key or os.getenv("DASHSCOPE_API_KEY")
                        or os.getenv("EMBED_API_KEY"))
        if not self.api_key:
            raise ValueError("Set DASHSCOPE_API_KEY or EMBED_API_KEY locally")
        self.base_url = (base_url or config.base_url or self.DEFAULT_BASE_URL).rstrip("/")

    def get_dimension(self) -> int:
        return self.dimensions

    def embed(self, texts, trace=None, **kwargs):
        import httpx

        self.validate_texts(texts)
        dimensions = kwargs.get("dimensions", self.dimensions)
        if dimensions != self.dimensions:
            raise ValueError("Embedding dimensions must match the configured collection")
        vectors = []
        with httpx.Client(timeout=60.0) as client:
            for start in range(0, len(texts), self.MAX_BATCH_SIZE):
                batch = texts[start:start + self.MAX_BATCH_SIZE]
                try:
                    response = client.post(
                        self.base_url + "/embeddings",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json={"model": self.model, "input": batch,
                              "dimensions": dimensions, "encoding_format": "float"},
                    )
                except httpx.RequestError:
                    raise RuntimeError("Bailian embedding connection failed") from None
                if response.status_code != 200:
                    raise RuntimeError(f"Bailian embedding HTTP {response.status_code}; check region, key and quota")
                try:
                    data = sorted(response.json()["data"], key=lambda item: item["index"])
                    if [item["index"] for item in data] != list(range(len(batch))):
                        raise ValueError("Unexpected response indices")
                    result = [item["embedding"] for item in data]
                    if any(len(vector) != dimensions for vector in result):
                        raise ValueError("Unexpected vector dimensions")
                except (KeyError, TypeError, ValueError):
                    raise RuntimeError("Invalid Bailian embedding response") from None
                vectors.extend(result)
        return vectors
