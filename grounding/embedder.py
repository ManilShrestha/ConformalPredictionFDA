"""
Text embedding module for semantic ontology search.

Uses OpenAI text-embedding-3-small for generating embeddings of medical concepts.
"""

import os
from typing import List, Optional
import numpy as np


class OpenAIEmbedder:
    """
    Generate embeddings using OpenAI's text-embedding-3-small model.

    This embedder is used for:
    1. One-time indexing of ontology concepts into Qdrant
    2. Query-time embedding of extracted entities for semantic search

    Cost estimates:
    - ~$0.02 per 1M tokens
    - One-time indexing of ~2.5M concepts: ~$0.05
    - Per-query cost: ~$0.0001
    """

    MODEL = "text-embedding-3-small"
    EMBEDDING_DIM = 1536
    MAX_BATCH_SIZE = 2048  # OpenAI limit

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the embedder with OpenAI client.

        Args:
            api_key: OpenAI API key. If not provided, uses OPENAI_API_KEY env var.
        """
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = self.MODEL
        self._embedding_dim = self.EMBEDDING_DIM

    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimension."""
        return self._embedding_dim

    def embed(self, texts: List[str], batch_size: int = 2000) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of texts to embed
            batch_size: Number of texts per API call (max 2048)

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])

        batch_size = min(batch_size, self.MAX_BATCH_SIZE)
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Clean texts (OpenAI doesn't like empty strings)
            batch = [t.strip() if t else " " for t in batch]

            response = self.client.embeddings.create(
                model=self.model,
                input=batch
            )

            # Extract embeddings in order
            batch_embeddings = [None] * len(batch)
            for item in response.data:
                batch_embeddings[item.index] = item.embedding

            all_embeddings.extend(batch_embeddings)

        return np.array(all_embeddings, dtype=np.float32)

    def embed_single(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding
        """
        text = text.strip() if text else " "

        response = self.client.embeddings.create(
            model=self.model,
            input=[text]
        )

        return response.data[0].embedding

    def embed_with_progress(self, texts: List[str], batch_size: int = 2000,
                           progress_callback=None) -> np.ndarray:
        """
        Generate embeddings with progress reporting.

        Args:
            texts: List of texts to embed
            batch_size: Number of texts per API call
            progress_callback: Optional callback(processed, total) for progress updates

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])

        batch_size = min(batch_size, self.MAX_BATCH_SIZE)
        all_embeddings = []
        total = len(texts)

        for i in range(0, total, batch_size):
            batch = texts[i:i + batch_size]
            batch = [t.strip() if t else " " for t in batch]

            response = self.client.embeddings.create(
                model=self.model,
                input=batch
            )

            batch_embeddings = [None] * len(batch)
            for item in response.data:
                batch_embeddings[item.index] = item.embedding

            all_embeddings.extend(batch_embeddings)

            if progress_callback:
                progress_callback(min(i + batch_size, total), total)

        return np.array(all_embeddings, dtype=np.float32)


# Convenience function for quick embedding
def get_embedder(api_key: Optional[str] = None) -> OpenAIEmbedder:
    """Get a configured embedder instance."""
    return OpenAIEmbedder(api_key=api_key)
