"""Проверки агента без запросов к настоящей LLM."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import asyncpg
import pytest
from openai import omit
from openai.types.chat import ChatCompletion
from pydantic import ValidationError
from pydantic_ai import ModelRetry
from pydantic_ai.exceptions import (
    ModelHTTPError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel
from starlette.datastructures import State

from music_mood_search.agent.context import AgentDeps, RequestLimiter, trim_turns
from music_mood_search.agent.errors import AgentError, gateway_diagnostics
from music_mood_search.agent.schemas import ChatRequest
from music_mood_search.agent.service import AgentService, request_fingerprint
from music_mood_search.agent.tools import check_selection
from music_mood_search.app import app
from music_mood_search.config import Settings


@pytest.fixture(autouse=True)
def no_network_models(monkeypatch):
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", False)


def test_message_validation_and_request_identity():
    payload = ChatRequest(message=" hello ")
    assert payload.message == "hello"
    assert request_fingerprint(payload) == request_fingerprint(
        ChatRequest(message="hello", request_id=uuid4())
    )
    assert request_fingerprint(payload) != request_fingerprint(
        payload.model_copy(update={"allow_playlist_write": True})
    )
    for message in (" ", "x" * 4001):
        with pytest.raises(ValidationError):
            ChatRequest(message=message)


def test_request_window_includes_failed_attempts_and_expires():
    now = [0.0]
    limiter = RequestLimiter(2, clock=lambda: now[0])
    limiter.reserve()
    limiter.reserve()
    with pytest.raises(AgentError) as error:
        limiter.reserve()
    assert error.value.status_code == 429
    assert error.value.retry_after == 60
    now[0] = 60
    limiter.reserve()
    assert len(limiter.started) == 1


def test_history_is_trimmed_by_whole_turns():
    first = [{"kind": "request", "text": "a"}, {"kind": "response", "text": "b"}]
    second = [{"kind": "request", "text": "c"}, {"kind": "response", "text": "d"}]
    assert trim_turns([first, second], 1, 10000) == [second]
    assert trim_turns([first, second], 6, 1) == []


def test_key_is_masked_and_missing_key_does_not_construct_client():
    settings = Settings(_env_file=None, llm_api_key="test-private-key")
    assert "test-private-key" not in repr(settings)
    assert "test-private-key" not in settings.model_dump_json()
    with pytest.raises(AgentError) as error:
        AgentService(Settings(_env_file=None, llm_api_key=None))
    assert error.value.status_code == 503


def test_selection_only_allows_observed_ids_and_protects_saved_order():
    first, second = uuid4(), uuid4()
    deps = AgentDeps(
        db=None,
        session_id=uuid4(),
        selected_ids=[first, second],
        known_tracks={first: object(), second: object()},
        allow_playlist_write=False,
        model_uri=None,
        limiter=RequestLimiter(20),
        max_context_bytes=64000,
    )
    check_selection(deps, [second, first])
    for invalid in ([uuid4()], [first, first]):
        with pytest.raises(ModelRetry, match="UUID|инструментами"):
            check_selection(deps, invalid)
    deps.created_playlist = object()
    with pytest.raises(ModelRetry, match="уже создан"):
        check_selection(deps, [second, first])


def local_service(**settings):
    def forbidden(messages, info):
        pytest.fail("Модель не должна вызываться в этом тесте")

    return AgentService(
        Settings(_env_file=None, llm_api_key=None, **settings),
        model=FunctionModel(forbidden),
    )


@pytest.mark.parametrize(
    ("exception", "status"),
    [
        (asyncpg.LockNotAvailableError("locked"), 409),
        (asyncpg.SerializationError("conflict"), 409),
        (asyncpg.UndefinedTableError("missing"), 503),
        (asyncpg.PostgresConnectionError("offline"), 503),
        (asyncpg.CannotConnectNowError("offline"), 503),
        (TimeoutError(), 504),
        (UsageLimitExceeded("budget"), 422),
        (UnexpectedModelBehavior("bad output"), 502),
        (ModelHTTPError(429, "test-model", body="private upstream body"), 429),
        (ModelHTTPError(401, "test-model", body="private upstream body"), 503),
        (ModelHTTPError(500, "test-model", body="private upstream body"), 502),
    ],
)
async def test_failures_return_safe_errors(exception, status, monkeypatch, caplog):
    caplog.set_level("INFO")
    service = local_service()
    monkeypatch.setattr(service, "_chat", AsyncMock(side_effect=exception))
    with pytest.raises(AgentError) as error:
        await service.chat(object(), ChatRequest(message="private prompt"))
    assert error.value.status_code == status
    assert "private upstream body" not in error.value.message
    assert "private prompt" not in caplog.text
    assert "private upstream body" not in caplog.text
    assert not service.slots.locked()


async def test_busy_and_total_timeout(monkeypatch):
    service = local_service(agent_max_concurrent_runs=1, agent_timeout_s=0.01)
    await service.slots.acquire()
    with pytest.raises(AgentError) as error:
        await service.chat(object(), ChatRequest(message="hello"))
    assert error.value.status_code == 503
    service.slots.release()

    async def slow(pool, payload):
        await asyncio.sleep(1)

    monkeypatch.setattr(service, "_chat", slow)
    with pytest.raises(AgentError) as error:
        await service.chat(object(), ChatRequest(message="hello"))
    assert error.value.status_code == 504
    assert not service.slots.locked()


async def test_api_exposes_safe_error_and_retry_header(client, monkeypatch):
    fake = SimpleNamespace(chat=AsyncMock(side_effect=AgentError(429, "busy", 5)))
    monkeypatch.setattr(
        app, "state", State({"agent_service": fake, "db_pool": object()})
    )
    response = await client.post("/api/v1/agent/chat", json={"message": "hello"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "5"
    assert response.json()["detail"]["message"] == "busy"
    assert "request_id" in response.json()["detail"]
    invalid = await client.post("/api/v1/agent/chat", json={"message": " "})
    assert invalid.status_code == 422


def test_tool_cards_use_same_human_first_policy_as_search():
    from music_mood_search.agent.context import track_payload
    from music_mood_search.catalog_schemas import CatalogTag

    def tag(category, value, source, version):
        return CatalogTag(
            category=category,
            tag=value,
            score=None,
            annotation_source=source,
            annotation_version=version,
        )

    track = SimpleNamespace(
        id=uuid4(),
        title=None,
        artist_name=None,
        duration=180,
        source_url="https://www.jamendo.com/track/101",
        descriptions=[],
        tags=[
            tag("genre", "rock", "song_describer", "human-v1"),
            tag("genre", "jazz", "mlflow", "models:/music-tagger/6"),
            tag("mood", "calm", "mlflow", "models:/music-tagger/6"),
            tag("mood", "energetic", "mlflow", "models:/music-tagger/7"),
        ],
    )
    assert [item["tag"] for item in track_payload(track)["tags"]] == ["rock"]
    selected = track_payload(track, "models:/music-tagger/6")["tags"]
    assert [item["tag"] for item in selected] == ["rock", "calm"]


def test_gateway_diagnostics_excludes_response_text():
    body = {
        "error": {
            "type": "invalid_request_error",
            "code": "unsupported_parameter",
            "param": "tools[0].function",
            "message": "private upstream body and prompt",
            "request": {"api_key": "private-key"},
        }
    }
    assert gateway_diagnostics(400, body) == {
        "status_code": 400,
        "type": "invalid_request_error",
        "code": "unsupported_parameter",
        "param": "tools[0].function",
    }
    assert gateway_diagnostics(502, "private response") == {"status_code": 502}
    assert gateway_diagnostics(400, {"code": "text with user data"}) == {
        "status_code": 400
    }


async def test_gateway_failure_exposes_status_without_response_text(monkeypatch):
    service = local_service()
    exception = ModelHTTPError(
        400,
        "test-model",
        body={
            "error": {
                "code": "unsupported_parameter",
                "message": "private upstream body",
            }
        },
    )
    monkeypatch.setattr(service, "_chat", AsyncMock(side_effect=exception))
    with pytest.raises(AgentError) as error:
        await service.chat(object(), ChatRequest(message="private prompt"))
    assert error.value.status_code == 502
    assert error.value.diagnostics == {
        "status_code": 400,
        "code": "unsupported_parameter",
    }
    assert "HTTP 400" in error.value.message
    assert "private upstream body" not in error.value.message


async def test_gateway_uses_compatible_provider_without_model_requests():
    service = AgentService(Settings(_env_file=None, llm_api_key="test-key"))
    try:
        model = service.agent.model
        assert model.provider.name == "educational-llm"
        assert not model.profile.get("openai_chat_supports_allowed_tools", False)
    finally:
        await service.aclose()


async def test_gateway_sends_max_tokens_without_network(monkeypatch):
    service = AgentService(Settings(_env_file=None, llm_api_key="test-key"))
    create = AsyncMock(side_effect=RuntimeError("captured local request"))
    monkeypatch.setattr(service.client.chat.completions, "create", create)
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", True)
    try:
        with pytest.raises(RuntimeError, match="captured local request"):
            await service.agent.model.request(
                [ModelRequest(parts=[UserPromptPart(content="test")])],
                model_settings={"max_tokens": 1200},
                model_request_parameters=ModelRequestParameters(),
            )
        create.assert_awaited_once()
        parameters = create.call_args.kwargs
        assert parameters["max_tokens"] == 1200
        assert parameters["max_completion_tokens"] is omit
    finally:
        await service.aclose()


async def test_gateway_merges_instructions_across_tools_and_history(monkeypatch):
    service = AgentService(Settings(_env_file=None, llm_api_key="test-key"))
    requests = []

    async def complete(**kwargs):
        requests.append(kwargs)
        step = len(requests)
        tool_name = "get_available_tags" if step % 2 else "final_result"
        arguments = "{}" if step % 2 else '{"answer":"Готово","track_ids":[]}'
        return ChatCompletion.model_validate(
            {
                "id": f"completion-{step}",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"call-{step}",
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": arguments,
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        )

    monkeypatch.setattr(
        service.client.chat.completions, "create", AsyncMock(side_effect=complete)
    )
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", True)
    tags = AsyncMock(return_value={"mood": ["calm"]})
    monkeypatch.setattr(
        "music_mood_search.agent.tools.catalog.get_available_tags", tags
    )
    deps = AgentDeps(
        db=None,
        session_id=uuid4(),
        selected_ids=[],
        known_tracks={},
        allow_playlist_write=False,
        model_uri=None,
        limiter=RequestLimiter(20),
        max_context_bytes=64000,
    )
    try:
        first = await service.agent.run("Получи теги", deps=deps)
        deps.allow_playlist_write = True
        await service.agent.run(
            "Получи теги ещё раз", deps=deps, message_history=first.all_messages()
        )
        assert len(requests) == 4
        assert tags.await_count == 2
        for request in requests:
            messages = request["messages"]
            assert messages[0]["role"] == "system"
            assert sum(m["role"] == "system" for m in messages) == 1
            assert "Ты музыкальный куратор" in messages[0]["content"]
            assert "Текущее состояние запроса" in messages[0]["content"]
        assert '"allow_playlist_write": false' in requests[0]["messages"][0]["content"]
        assert '"allow_playlist_write": true' in requests[2]["messages"][0]["content"]
        assert any(m["role"] == "tool" for m in requests[1]["messages"])
        assert sum(m["role"] == "user" for m in requests[2]["messages"]) == 2
    finally:
        await service.aclose()
