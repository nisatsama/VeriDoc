"""Chat and grounded Q&A API endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request, Response, status

from app.api.dependencies import get_generation_service
from app.core.middleware import resolve_request_id as _resolve_request_id
from app.schemas.chat import ChatQueryRequest, ChatQueryResponse
from app.services.generation_service import GenerationService

router = APIRouter(prefix="/chat", tags=["chat"])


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
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> ChatQueryResponse:
    """Execute hybrid retrieval and grounded LLM answer generation."""
    state_request_id: str | None = getattr(request.state, "request_id", None)
    request_id = state_request_id or _resolve_request_id(x_request_id)
    response.headers["X-Request-ID"] = request_id
    return await generation_service.answer_question(payload, request_id=request_id)
