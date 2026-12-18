"""Explicit operator gate for the remote record profile."""

import os

from people_context.adapters.neuraldeep_embeddings import NeuralDeepEmbeddingProvider


def create_records_provider() -> NeuralDeepEmbeddingProvider:
    """Create the approved provider only when the operator enabled it."""
    if os.environ.get("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS") != "1":
        raise ValueError("remote records profile is disabled")
    return NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1")
