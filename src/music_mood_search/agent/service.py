"""Запуск агента, изоляция сессий и атомарное сохранение результата."""

import asyncio
import hashlib
import json
import logging
from time import perf_counter
from uuid import uuid4

import asyncpg
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI
from opentelemetry import trace
from pydantic_ai.exceptions import (
    ModelHTTPError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.usage import UsageLimits

from music_mood_search.agent.context import (
    AgentDeps,
    RequestLimiter,
    SessionDatabase,
    trim_turns,
)
from music_mood_search.agent.errors import AgentError, gateway_diagnostics
from music_mood_search.agent.schemas import AgentUsage, ChatRequest, ChatResponse
from music_mood_search.agent.telemetry import agent_instruments
from music_mood_search.agent.tools import build_agent
from music_mood_search.config import Settings
from music_mood_search.playlist_schemas import PlaylistSummary
from music_mood_search.services.catalog import get_tracks_by_ids

logger = logging.getLogger("music_mood_search.agent.service")


def request_fingerprint(payload: ChatRequest) -> str:
    data = payload.model_dump(mode="json", exclude={"request_id"})
    encoded = json.dumps(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def decode_json(value):
    return json.loads(value) if isinstance(value, str) else value


class AgentService:
    def __init__(self, settings: Settings, model=None):
        self.settings = settings
        self.client = None
        if model is None:
            key = settings.llm_api_key
            if key is None or not key.get_secret_value().strip():
                raise AgentError(503, "Агент не настроен: задайте LLM_API_KEY")
            self.client = AsyncOpenAI(
                base_url=settings.llm_base_url,
                api_key=key.get_secret_value(),
                max_retries=0,
                timeout=settings.agent_model_timeout_s,
            )
            model = OpenAIChatModel(
                settings.llm_model,
                provider=OpenAICompatibleProvider(
                    "educational-llm",
                    openai_client=self.client,
                    profile=OpenAIModelProfile(
                        openai_chat_supports_max_completion_tokens=False,
                        openai_chat_supports_multiple_system_messages=False,
                    ),
                ),
            )
        self.agent = build_agent(
            model,
            {
                "max_tokens": 1200,
                "temperature": 0.2,
                "parallel_tool_calls": False,
                "timeout": settings.agent_model_timeout_s,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
        )
        self.limiter = RequestLimiter(settings.agent_requests_per_minute)
        self.slots = asyncio.Semaphore(settings.agent_max_concurrent_runs)

    async def aclose(self) -> None:
        if self.client is not None:
            await self.client.close()

    async def chat(self, pool: asyncpg.Pool, payload: ChatRequest) -> ChatResponse:
        if self.slots.locked():
            raise AgentError(503, "Агент занят, повторите запрос", retry_after=2)
        started = perf_counter()
        outcome = "error"
        metrics = agent_instruments()
        try:
            async with self.slots:
                async with asyncio.timeout(self.settings.agent_timeout_s):
                    with trace.get_tracer(__name__).start_as_current_span(
                        "agent.run",
                        record_exception=False,
                        set_status_on_exception=False,
                    ):
                        response = await self._chat(pool, payload)
                        outcome = "ok"
                        logger.info(
                            "Agent run completed",
                            extra={
                                "event": "agent_completed",
                                "session_id": str(response.session_id),
                                "request_id": str(payload.request_id),
                                "requests": response.usage.requests,
                                "tool_calls": response.usage.tool_calls,
                                "input_tokens": response.usage.input_tokens,
                                "output_tokens": response.usage.output_tokens,
                            },
                        )
                        return response
        except AgentError:
            raise
        except (asyncpg.LockNotAvailableError, asyncpg.SerializationError):
            raise AgentError(409, "Сессия обрабатывается, повторите запрос") from None
        except asyncpg.UndefinedTableError:
            raise AgentError(
                503,
                "Для агента требуется миграция 005_agent_sessions.sql",
            ) from None
        except (asyncpg.PostgresConnectionError, asyncpg.CannotConnectNowError):
            raise AgentError(503, "База данных временно недоступна") from None
        except (TimeoutError, APITimeoutError):
            raise AgentError(
                504,
                "Истекло время ожидания агента; изменения отменены",
            ) from None
        except APIConnectionError:
            raise AgentError(503, "LLM-шлюз временно недоступен") from None
        except ModelHTTPError as exc:
            diagnostics = gateway_diagnostics(exc.status_code, exc.body)
            if exc.status_code == 429:
                raise AgentError(
                    429,
                    "Достигнут лимит учебного LLM-шлюза",
                    60,
                    diagnostics=diagnostics,
                ) from None
            if exc.status_code in (401, 403):
                raise AgentError(
                    503,
                    "Шлюз отклонил ключ LLM: проверьте настройки",
                    diagnostics=diagnostics,
                ) from None
            raise AgentError(
                502,
                f"LLM-шлюз вернул HTTP {exc.status_code}: {diagnostics}",
                diagnostics=diagnostics,
            ) from None
        except UsageLimitExceeded:
            raise AgentError(
                422,
                "Превышен бюджет агента; изменения отменены",
            ) from None
        except UnexpectedModelBehavior:
            raise AgentError(
                502,
                "Модель не завершила корректный ответ; изменения отменены",
            ) from None
        finally:
            elapsed = perf_counter() - started
            metrics["runs"].add(1, {"result": outcome})
            metrics["duration"].record(elapsed, {"result": outcome})
            logger.info(
                "Agent run finished",
                extra={
                    "event": "agent_finished",
                    "request_id": str(payload.request_id),
                    "outcome": outcome,
                    "duration_ms": round(elapsed * 1000, 2),
                },
            )

    async def _chat(self, pool: asyncpg.Pool, payload: ChatRequest) -> ChatResponse:
        digest = request_fingerprint(payload)
        async with pool.acquire() as connection:
            # Вложенный поиск использует тот же repeatable_read и savepoint.
            async with connection.transaction(isolation="repeatable_read"):
                locked = await connection.fetchval(
                    "SELECT pg_try_advisory_xact_lock(hashtextextended($1::text, 0))",
                    "agent-turn:" + str(payload.request_id),
                )
                if not locked:
                    raise AgentError(409, "Этот request_id уже обрабатывается")
                cached = await connection.fetchrow(
                    "SELECT request_sha256, response FROM agent_turns "
                    "WHERE request_id = $1",
                    payload.request_id,
                )
                if cached is not None:
                    if cached["request_sha256"] != digest:
                        raise AgentError(
                            409,
                            "request_id уже использован с другим запросом",
                        )
                    return ChatResponse.model_validate(decode_json(cached["response"]))
                session_id = payload.session_id
                if session_id is None:
                    session_id = uuid4()
                    await connection.execute(
                        "INSERT INTO agent_sessions (id) VALUES ($1)", session_id
                    )
                session = await connection.fetchrow(
                    "SELECT turns, selected_track_ids FROM agent_sessions "
                    "WHERE id = $1 FOR UPDATE NOWAIT",
                    session_id,
                )
                if session is None:
                    raise AgentError(404, "Сессия не найдена")
                known = await get_tracks_by_ids(
                    connection, session["selected_track_ids"]
                )
                known = {
                    key: track
                    for key, track in known.items()
                    if track.status == "ready"
                }
                selected = [
                    key for key in session["selected_track_ids"] if key in known
                ]
                deps = AgentDeps(
                    db=SessionDatabase(connection),
                    session_id=session_id,
                    selected_ids=selected,
                    known_tracks=known,
                    allow_playlist_write=payload.allow_playlist_write,
                    model_uri=payload.model_uri,
                    limiter=self.limiter,
                    max_context_bytes=self.settings.agent_context_bytes,
                )
                turns = trim_turns(
                    decode_json(session["turns"]),
                    self.settings.agent_history_turns,
                    self.settings.agent_history_bytes,
                )
                history = ModelMessagesTypeAdapter.validate_python(
                    [message for turn in turns for message in turn]
                )
                result = await self.agent.run(
                    payload.message,
                    deps=deps,
                    message_history=history,
                    usage_limits=UsageLimits(
                        request_limit=self.settings.agent_request_limit,
                        tool_calls_limit=self.settings.agent_tool_limit,
                        total_tokens_limit=self.settings.agent_token_limit,
                    ),
                )
                usage = result.usage
                playlist = deps.created_playlist
                response = ChatResponse(
                    session_id=session_id,
                    request_id=payload.request_id,
                    answer=result.output.answer,
                    selection=[deps.known_tracks[key] for key in deps.selected_ids],
                    created_playlist=(
                        PlaylistSummary(
                            id=playlist.id,
                            name=playlist.name,
                            description=playlist.description,
                            created_at=playlist.created_at,
                            track_count=playlist.track_count,
                        )
                        if playlist is not None
                        else None
                    ),
                    usage=AgentUsage(
                        requests=usage.requests,
                        tool_calls=usage.tool_calls,
                        input_tokens=usage.input_tokens or 0,
                        output_tokens=usage.output_tokens or 0,
                    ),
                    tools=deps.events,
                )
                turns.append(json.loads(result.new_messages_json()))
                turns = trim_turns(
                    turns,
                    self.settings.agent_history_turns,
                    self.settings.agent_history_bytes,
                )
                await connection.execute(
                    "UPDATE agent_sessions SET turns = $2::jsonb, "
                    "selected_track_ids = $3::uuid[], updated_at = NOW() WHERE id = $1",
                    session_id,
                    json.dumps(turns),
                    deps.selected_ids,
                )
                await connection.execute(
                    "INSERT INTO agent_turns "
                    "(request_id, session_id, request_sha256, response) "
                    "VALUES ($1, $2, $3, $4::jsonb)",
                    payload.request_id,
                    session_id,
                    digest,
                    response.model_dump_json(),
                )
        return response
