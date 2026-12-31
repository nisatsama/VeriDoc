"""Shared FastAPI dependencies for configuration, database, and health checks."""

from collections.abc import AsyncGenerator
from typing import Annotated

from arq.connections import ArqRedis
from fastapi import Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.audit import emit_audit_event
from app.core.auth import AuthenticatedPrincipal, authenticate_request
from app.core.cache import CacheBackendProtocol, RedisCacheBackend
from app.core.config import Settings, get_settings
from app.core.constants import IngestionExecutionMode
from app.core.exceptions import RateLimitExceededError, UnauthorizedError
from app.core.rate_limit import RateLimiterProtocol, RedisRateLimiter
from app.core.storage import StorageBackendProtocol, build_storage_backend
from app.db.session import check_database_health
from app.ingestion.embeddings import (
    CachedQueryEmbedder,
    EmbeddingProvider,
    build_embedding_provider,
)
from app.llm.provider import LLMProvider, build_llm_provider
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.evaluation_repository import EvaluationRepository
from app.repositories.query_repository import QueryRepository
from app.retrieval.cache import RetrievalCache
from app.retrieval.keyword_search import PostgresLexicalSearcher
from app.retrieval.reranker import CrossEncoderReranker, RerankerProtocol
from app.retrieval.vector_search import PgVectorSearcher
from app.services.abstention_service import EvidenceSufficiencyEvaluator
from app.services.citation_service import CitationService
from app.services.document_service import DocumentService
from app.services.generation_service import GenerationService
from app.services.ingestion_service import IngestionQueueProtocol
from app.services.retrieval_service import RetrievalService
from app.workers.queue import ArqIngestionQueue, check_redis_health


def get_app_settings(request: Request) -> Settings:
    """Provide application settings attached to app state (or cached fallback)."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    return app_settings if app_settings is not None else get_settings()


def get_db_engine(request: Request) -> AsyncEngine:
    """Retrieve the application-scoped AsyncEngine from FastAPI app state."""
    return request.app.state.db_engine  # type: ignore[no-any-return]


def get_redis_pool(request: Request) -> ArqRedis | None:
    """Retrieve the application-scoped ArqRedis pool from FastAPI app state."""
    return getattr(request.app.state, "redis_pool", None)


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    """Provide an async database session per request."""
    session_factory = request.app.state.db_session_factory
    async with session_factory() as session:
        yield session


async def get_database_health_status(
    engine: Annotated[AsyncEngine, Depends(get_db_engine)],
) -> bool:
    """Check whether PostgreSQL is reachable."""
    return await check_database_health(engine)


async def get_redis_health_status(
    redis_pool: Annotated[ArqRedis | None, Depends(get_redis_pool)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> bool:
    """Check whether Redis is reachable."""
    return await check_redis_health(
        redis_pool,
        timeout_seconds=settings.redis_connect_timeout_seconds,
    )


def get_storage_backend(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> StorageBackendProtocol:
    """Return lazily cached application-scoped StorageBackendProtocol (local or S3/B2)."""
    cached: StorageBackendProtocol | None = getattr(request.app.state, "storage_backend", None)
    if cached is not None:
        return cached
    storage = build_storage_backend(settings)
    request.app.state.storage_backend = storage
    return storage


def get_ingestion_queue(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    redis_pool: Annotated[ArqRedis | None, Depends(get_redis_pool)],
) -> IngestionQueueProtocol | None:
    """Provide InProcessIngestionDispatcher (in_process mode) or ArqIngestionQueue (arq mode)."""
    if settings.ingestion_execution_mode == IngestionExecutionMode.IN_PROCESS:
        dispatcher: IngestionQueueProtocol | None = getattr(
            request.app.state,
            "in_process_dispatcher",
            None,
        )
        return dispatcher
    if redis_pool is None:
        return None
    return ArqIngestionQueue(redis_pool)


def get_cache_backend(
    redis_pool: Annotated[ArqRedis | None, Depends(get_redis_pool)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> CacheBackendProtocol | None:
    """Provide RedisCacheBackend when caching is enabled and Redis is connected."""
    if not settings.cache_enabled or redis_pool is None:
        return None
    return RedisCacheBackend(redis_pool)


def get_document_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    queue: Annotated[IngestionQueueProtocol | None, Depends(get_ingestion_queue)],
    cache: Annotated[CacheBackendProtocol | None, Depends(get_cache_backend)],
    storage: Annotated[StorageBackendProtocol, Depends(get_storage_backend)],
) -> DocumentService:
    """Construct a request-scoped DocumentService with repo, settings, queue, cache, storage."""
    repository = DocumentRepository(session=session)
    return DocumentService(
        repository=repository,
        settings=settings,
        queue=queue,
        cache=cache,
        storage=storage,
    )


def get_embedder(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> EmbeddingProvider:
    """Return a lazily cached application-scoped EmbeddingProvider."""
    cached: EmbeddingProvider | None = getattr(request.app.state, "embedder", None)
    if cached is not None:
        return cached
    base_embedder = build_embedding_provider(settings)
    embedder: EmbeddingProvider = (
        CachedQueryEmbedder(
            base_embedder,
            ttl_seconds=float(settings.embedding_cache_ttl_seconds),
        )
        if settings.cache_enabled
        else base_embedder
    )
    request.app.state.embedder = embedder
    return embedder


def get_reranker(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> RerankerProtocol | None:
    """Return a lazily cached CrossEncoderReranker only when reranking is enabled."""
    if not settings.reranker_enabled:
        return None
    cached: RerankerProtocol | None = getattr(request.app.state, "reranker", None)
    if cached is not None:
        return cached
    reranker = CrossEncoderReranker(model_name=settings.reranker_model_name)
    request.app.state.reranker = reranker
    return reranker


def get_retrieval_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    embedder: Annotated[EmbeddingProvider, Depends(get_embedder)],
    reranker: Annotated[RerankerProtocol | None, Depends(get_reranker)],
    cache_backend: Annotated[CacheBackendProtocol | None, Depends(get_cache_backend)],
) -> RetrievalService:
    """Construct a request-scoped RetrievalService using lexical + pgvector search + cache."""
    doc_repo = DocumentRepository(session=session)
    chunk_repo = ChunkRepository(
        session=session,
        embedding_dimension=settings.embedding_dimension,
        ef_search=settings.pgvector_ef_search,
    )
    lexical_searcher = PostgresLexicalSearcher(session=session)
    vector_searcher = PgVectorSearcher(chunk_repository=chunk_repo, embedder=embedder)
    retrieval_cache = (
        RetrievalCache(cache_backend, ttl_seconds=settings.retrieval_cache_ttl_seconds)
        if cache_backend is not None
        else None
    )
    return RetrievalService(
        document_repository=doc_repo,
        lexical_searcher=lexical_searcher,
        vector_searcher=vector_searcher,
        settings=settings,
        reranker=reranker,
        cache=retrieval_cache,
    )


def get_llm_provider(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> LLMProvider:
    """Return a lazily cached application-scoped LLMProvider from settings."""
    cached: LLMProvider | None = getattr(request.app.state, "llm_provider", None)
    if cached is not None:
        return cached
    provider = build_llm_provider(settings)
    request.app.state.llm_provider = provider
    return provider


def get_citation_service(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> CitationService:
    """Construct a request-scoped CitationService backed by PostgreSQL repositories."""
    return CitationService(
        chunk_repository=ChunkRepository(session=session),
        document_repository=DocumentRepository(session=session),
    )


def get_sufficiency_evaluator() -> EvidenceSufficiencyEvaluator:
    """Construct an independent EvidenceSufficiencyEvaluator."""
    return EvidenceSufficiencyEvaluator()


def get_generation_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    llm_provider: Annotated[LLMProvider, Depends(get_llm_provider)],
    citation_service: Annotated[CitationService, Depends(get_citation_service)],
    sufficiency_evaluator: Annotated[
        EvidenceSufficiencyEvaluator, Depends(get_sufficiency_evaluator)
    ],
) -> GenerationService:
    """Construct GenerationService with retrieval, LLM, verification, abstention, and logging."""
    query_repo = QueryRepository(session=session)
    return GenerationService(
        retrieval_service=retrieval_service,
        llm_provider=llm_provider,
        query_repository=query_repo,
        settings=settings,
        citation_service=citation_service,
        sufficiency_evaluator=sufficiency_evaluator,
    )


def get_evaluation_repository(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> EvaluationRepository:
    """Construct a request-scoped EvaluationRepository for read-only result queries."""
    return EvaluationRepository(session=session)


def get_query_repository(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> QueryRepository:
    """Construct a request-scoped QueryRepository for chat history lookups."""
    return QueryRepository(session=session)


def get_current_principal(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> AuthenticatedPrincipal:
    """Authenticate caller when AUTH_ENABLED=true; otherwise return anonymous global principal."""
    request_id: str | None = getattr(request.state, "request_id", None)
    try:
        principal = authenticate_request(
            settings,
            x_api_key=x_api_key,
            authorization=authorization,
        )
    except UnauthorizedError:
        emit_audit_event(
            "auth.authenticate",
            outcome="denied",
            enabled=settings.audit_log_enabled,
            request_id=request_id,
            details={"path": request.url.path, "method": request.method},
        )
        raise
    return principal


def get_rate_limiter(
    redis_pool: Annotated[ArqRedis | None, Depends(get_redis_pool)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> RateLimiterProtocol | None:
    """Return RedisRateLimiter when rate limiting is enabled and Redis is available."""
    if not settings.rate_limit_enabled or redis_pool is None:
        return None
    return RedisRateLimiter(redis_pool, fail_open=settings.rate_limit_fail_open)


def _rate_limit_subject(request: Request, principal: AuthenticatedPrincipal) -> str:
    if principal.auth_method != "disabled":
        return f"ns:{principal.namespace}"
    client_host = request.client.host if request.client is not None else "unknown"
    return f"ip:{client_host}"


async def enforce_api_rate_limit(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    limiter: Annotated[RateLimiterProtocol | None, Depends(get_rate_limiter)],
) -> None:
    """Enforce per-client API quota when RATE_LIMIT_ENABLED=true."""
    if not settings.rate_limit_enabled or limiter is None:
        return
    result = await limiter.check(
        bucket="api",
        subject=_rate_limit_subject(request, principal),
        limit=settings.rate_limit_requests_per_minute,
        window_seconds=60,
    )
    if not result.allowed:
        emit_audit_event(
            "rate_limit.api",
            outcome="blocked",
            enabled=settings.audit_log_enabled,
            request_id=getattr(request.state, "request_id", None),
            actor=principal.principal_id,
            details={"path": request.url.path, "limit": result.limit},
        )
        raise RateLimitExceededError(
            "API rate limit exceeded. Please retry later.",
            retry_after_seconds=result.retry_after_seconds,
        )


async def enforce_upload_rate_limit(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    limiter: Annotated[RateLimiterProtocol | None, Depends(get_rate_limiter)],
) -> None:
    """Enforce stricter per-client quota on document upload endpoints."""
    if not settings.rate_limit_enabled or limiter is None:
        return
    result = await limiter.check(
        bucket="upload",
        subject=_rate_limit_subject(request, principal),
        limit=settings.rate_limit_upload_requests_per_minute,
        window_seconds=60,
    )
    if not result.allowed:
        emit_audit_event(
            "rate_limit.upload",
            outcome="blocked",
            enabled=settings.audit_log_enabled,
            request_id=getattr(request.state, "request_id", None),
            actor=principal.principal_id,
            details={"path": request.url.path, "limit": result.limit},
        )
        raise RateLimitExceededError(
            "Upload rate limit exceeded. Please retry later.",
            retry_after_seconds=result.retry_after_seconds,
        )
