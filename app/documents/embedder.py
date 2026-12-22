"""Turns text into vectors with a small model that runs on this computer."""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Protocol

import numpy as np

from app.config import DocumentLanguages
from app.documents.reader import DocumentError

# The model for each DOCUMENT_LANGUAGES setting, and its download size in MB.
MODELS = {
    DocumentLanguages.ENGLISH: ("BAAI/bge-small-en-v1.5", 65),
    DocumentLanguages.MULTILINGUAL: ("google/embeddinggemma-300m", 1240),
}
MODEL_NAME = MODELS[DocumentLanguages.ENGLISH][0]


class Embedder(Protocol):
    """Returns one unit-length vector per row, so a dot product is the cosine similarity."""

    model_name: str  # vectors from different models can't be compared

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Embed text to be searched."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query."""


class LocalEmbedder:
    """Needs no API key, and no document text leaves the computer."""

    def __init__(self, cache_dir: Path, model_name: str = MODEL_NAME) -> None:
        self._cache_dir = cache_dir
        self.model_name = model_name

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding  # slow to import, so only when first needed

        try:
            return TextEmbedding(self.model_name, cache_dir=str(self._cache_dir))
        except Exception as exc:  # the download can fail in many ways
            size = next((mb for name, mb in MODELS.values() if name == self.model_name), None)
            download = f"about {size:,} MB" if size else "it"
            raise DocumentError(
                "The document search model could not be loaded. Its first use needs an internet "
                f"connection to download {download}. Check the connection and try again."
            ) from exc

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.array(list(self._model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)
