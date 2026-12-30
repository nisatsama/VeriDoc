"""Chat, grounded Q&A, and persistent conversation history API endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status

from app.api.dependencies import (
    enforce_api_rate_limit,
    get_app_settings,
    get_current_principal,
    get_generation_service,
    get_query_repository,
)
from app.core.audit import emit_audit_event
from app.core.auth import AuthenticatedPrincipal
from app.core.config import Settings
from app.core.middleware import resolve_request_id as _resolve_request_id
from app.repositories.query_repository import QueryRepository
from app.schemas.chat import (
    ChatHistoryItemResponse,
    ChatHistoryListResponse,
    ChatQueryRequest,
    ChatQueryResponse,
)
from app.services.generation_service import GenerationService

router = APIRouter(
    prefix="/chat",
    tags=["chat"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.post(
    "/query",
    response_model=ChatQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Answer a question grounded in uploaded documents",
)
async def query_documents(
    payload: ChatQueryRequest,
    request: Request,
    response: Response,
    generation_service: Annotated[GenerationService, Depends(get_generation_service)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> ChatQueryResponse:
    """Execute hybrid retrieval and grounded LLM answer generation."""
    state_request_id: str | None = getattr(request.state, "request_id", None)
    request_id = state_request_id or _resolve_request_id(x_request_id)
    response.headers["X-Request-ID"] = request_id
    owner_id = principal.owner_id
    result = (
        await generation_service.answer_question(
            payload,
            request_id=request_id,
            owner_id=owner_id,
        )
        if owner_id is not None
        else await generation_service.answer_question(payload, request_id=request_id)
    )
    emit_audit_event(
        "chat.query",
        outcome=result.status.value.lower(),
        enabled=settings.audit_log_enabled,
        request_id=request_id,
        actor=principal.principal_id,
        resource_type="query_log",
        resource_id=str(result.query_id),
        details={
            "abstained": result.abstained,
            "citation_count": len(result.citations),
        },
    )
    return result


@router.get(
    "/history",
    response_model=ChatHistoryListResponse,
    status_code=status.HTTP_200_OK,
    summary="List persisted Q&A history with optional conversation filtering",
)
async def list_chat_history(
    query_repo: Annotated[QueryRepository, Depends(get_query_repository)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    conversation_id: Annotated[
        str | None,
        Query(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._:-]{1,64}$"),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChatHistoryListResponse:
    """Return paginated historical Q&A turns ordered newest first."""
    owner_id = principal.owner_id
    if owner_id is not None:
        rows, total = await query_repo.list_history(
            conversation_id=conversation_id,
            owner_id=owner_id,
            limit=limit,
            offset=offset,
        )
    else:
        rows, total = await query_repo.list_history(
            conversation_id=conversation_id,
            limit=limit,
            offset=offset,
        )
    return ChatHistoryListResponse(
        items=[
            ChatHistoryItemResponse(
                query_id=row.id,
                request_id=row.request_id,
                conversation_id=row.conversation_id,
                question=row.question,
                answer=row.answer,
                abstained=row.abstained,
                citations=row.citations or [],
                status=row.status,
                provider=row.provider,
                model=row.model,
                latency_ms=row.latency_ms,
                created_at=row.created_at,
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )
