"""Exact (brute-force) embedding search for NeMo Guardrails when `annoy` is unavailable.

NeMo's default index uses `annoy`, which ships only as source and needs a C++ compiler
(for example, it cannot be installed on Windows without Visual C++ Build Tools). The guardrail
index holds about a hundred example utterances, so an exact numpy cosine search is fast and
returns the same neighbours. Scores use NeMo's convention: 1 - d/2, with d the angular
distance sqrt(2 - 2 * cos), so similarity thresholds mean the same with either index.
"""

from functools import partial
from importlib.util import find_spec
from typing import List, Optional

import numpy as np
from nemoguardrails.embeddings.index import EmbeddingsIndex, IndexItem
from nemoguardrails.embeddings.providers import init_embedding_model
from nemoguardrails.rails.llm.config import EmbeddingsCacheConfig

PROVIDER_NAME = "exact"


def annoy_available() -> bool:
    return find_spec("annoy") is not None


class ExactEmbeddingsIndex(EmbeddingsIndex):
    def __init__(
        self,
        embedding_model: str,
        embedding_engine: str,
        embedding_params: Optional[dict] = None,
        search_threshold: Optional[float] = None,
        **_unused,
    ):
        self._embedding_model = embedding_model
        self._embedding_engine = embedding_engine
        self._embedding_params = embedding_params or {}
        self._search_threshold = search_threshold if search_threshold is not None else float("inf")
        self._model = None
        self._items: List[IndexItem] = []
        self._vectors: Optional[np.ndarray] = None

    @property
    def embedding_size(self):
        return None if self._vectors is None else self._vectors.shape[1]

    @property
    def cache_config(self):
        return EmbeddingsCacheConfig()

    async def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        if self._model is None:
            self._model = init_embedding_model(
                embedding_model=self._embedding_model,
                embedding_engine=self._embedding_engine,
                embedding_params=self._embedding_params,
            )
        return await self._model.encode_async(texts)

    async def add_item(self, item: IndexItem):
        self._items.append(item)
        self._vectors = None

    async def add_items(self, items: List[IndexItem]):
        self._items.extend(items)
        self._vectors = None

    async def build(self):
        if not self._items:
            self._vectors = np.zeros((0, 0))
            return
        vectors = np.asarray(await self._get_embeddings([i.text for i in self._items]), float)
        self._vectors = _normalize(vectors)

    async def search(
        self, text: str, max_results: int, threshold: Optional[float] = None
    ) -> List[IndexItem]:
        if self._vectors is None:
            await self.build()
        if not self._items:
            return []
        query = _normalize(np.asarray(await self._get_embeddings([text]), float))[0]
        cosine = np.clip(self._vectors @ query, -1.0, 1.0)
        distance = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * cosine))
        order = np.argsort(distance, kind="stable")[:max_results]
        limit = self._search_threshold if threshold is None else threshold
        return [
            self._items[i] for i in order if limit == float("inf") or 1 - distance[i] / 2 >= limit
        ]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def register(rails) -> None:
    """Register the exact index on an LLMRails instance, using NeMo's default embedding model."""
    rails.register_embedding_search_provider(
        PROVIDER_NAME,
        partial(
            ExactEmbeddingsIndex,
            embedding_model=rails.default_embedding_model,
            embedding_engine=rails.default_embedding_engine,
            embedding_params=getattr(rails, "default_embedding_params", None),
        ),
    )
