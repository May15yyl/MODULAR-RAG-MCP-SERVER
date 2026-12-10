"""Reuse the tested project embedding adapter, including batching and dimensions."""
import asyncio
from ragas.embeddings.base import BaseRagasEmbedding
from src.providers.embedding.embedding_factory import EmbeddingFactory

class ProjectEmbeddings(BaseRagasEmbedding):
    def __init__(self,settings):
        super().__init__()
        self.provider=EmbeddingFactory.create(settings)
    def embed_text(self,text,**kwargs):
        return self.provider.embed([text])[0]
    async def aembed_text(self,text,**kwargs):
        return await asyncio.to_thread(self.embed_text,text)
    def embed_texts(self,texts,**kwargs):
        return self.provider.embed(texts) if texts else []
    async def aembed_texts(self,texts,**kwargs):
        return await asyncio.to_thread(self.embed_texts,texts)
