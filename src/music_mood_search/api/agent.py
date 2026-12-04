from fastapi import APIRouter, HTTPException, Request

from music_mood_search.agent.errors import AgentError
from music_mood_search.agent.schemas import ChatRequest, ChatResponse
from music_mood_search.api.dependencies import get_db_pool
from music_mood_search.config import get_settings

router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


def get_agent_service(request: Request):
    service = getattr(request.app.state, "agent_service", None)
    if service is None:
        try:
            from music_mood_search.agent.service import AgentService
        except ImportError:
            raise AgentError(
                503,
                "Установите зависимости агента через uv sync",
            ) from None
        service = AgentService(get_settings())
        request.app.state.agent_service = service
    return service


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        service = get_agent_service(request)
        return await service.chat(get_db_pool(request), payload)
    except AgentError as exc:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        detail = {"message": exc.message, "request_id": str(payload.request_id)}
        if exc.diagnostics is not None:
            detail["upstream"] = exc.diagnostics
        raise HTTPException(
            status_code=exc.status_code,
            detail=detail,
            headers=headers,
        ) from None
