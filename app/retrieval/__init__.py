"""Hybrid retrieval components (lexical, vector, RRF fusion, optional reranker)."""

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword_search import (
    PostgresLexicalSearcher,
    build_websearch_or_query,
    escape_like_pattern,
    extract_exact_identifiers,
)
from app.retrieval.models import LexicalSearchHit, RetrievedChunk, VectorSearchHit
from app.retrieval.reranker import CrossEncoderReranker, NoOpReranker, RerankerProtocol
from app.retrieval.vector_search import PgVectorSearcher

__all__ = [
    "CrossEncoderReranker",
    "LexicalSearchHit",
    "NoOpReranker",
    "PgVectorSearcher",
    "PostgresLexicalSearcher",
    "RerankerProtocol",
    "RetrievedChunk",
    "VectorSearchHit",
    "build_websearch_or_query",
    "escape_like_pattern",
    "extract_exact_identifiers",
    "reciprocal_rank_fusion",
]
