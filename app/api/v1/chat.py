"""Chat and grounded Q&A API endpoints."""

import re
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Response, status

from app.api.dependencies import get_generation_service
from app.schemas.chat import ChatQueryRequest, ChatQueryResponse
from app.services.generation_service import GenerationService

router = APIRouter(prefix="/chat", tags=["chat"])

_REQUEST_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def _resolve_request_id(header_value: str | None) -> str:
    """Use caller-provided safe correlation ID or generate a fresh UUID hex ID."""
    if header_value is not None:
        cleaned = header_value.strip()
        if cleaned and _REQUEST_ID_SAFE_RE.match(cleaned):
            return cleaned
    return uuid.uuid4().hex


@router.post(
    "/query",
    response_model=ChatQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Answer a question grounded in uploaded documents",
)
async def query_documents(
    payload: ChatQueryRequest,
    response: Response,
    generation_service: Annotated[GenerationService, Depends(get_generation_service)],
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> ChatQueryResponse:
    """Execute hybrid retrieval and grounded LLM answer generation."""
    request_id = _resolve_request_id(x_request_id)
    response.headers["X-Request-ID"] = request_id
    return await generation_service.answer_question(payload, request_id=request_id)
