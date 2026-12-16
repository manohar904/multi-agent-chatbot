"""Turns text into vectors with a small model that runs on this computer."""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # English; downloads about 65 MB on first use


class Embedder(Protocol):
    """Returns one unit-length vector per row, so a dot product is the cosine similarity."""

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Embed text to be searched."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query."""


class LocalEmbedder:
    """Needs no API key, and no document text leaves the computer."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding  # slow to import, so only when first needed

        return TextEmbedding(MODEL_NAME, cache_dir=str(self._cache_dir))

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.array(list(self._model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)
