"""Tool calling и память агента на PostgreSQL, без внешней LLM."""

from collections import deque
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from starlette.datastructures import State

from music_mood_search.agent.errors import AgentError
from music_mood_search.agent.schemas import ChatRequest
from music_mood_search.agent.service import AgentService
from music_mood_search.app import app
from music_mood_search.config import Settings
from music_mood_search.services import catalog, playlists
from music_mood_search.song_describer import (
    ImportedCaption,
    ImportedTrack,
    SongDescriberDataset,
)


@pytest.fixture(autouse=True)
def no_network_models(monkeypatch):
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", False)


@pytest_asyncio.fixture
async def agent_catalog(catalog_pool):
    tracks = [
        ImportedTrack(
            external_id=str(number),
            artist_external_id="1",
            album_external_id="1",
            duration=180,
            source_tags={"genre": ["electronic"]},
            tags={"genre": ["electronic"], "mood": ["calm"]},
            descriptions=[ImportedCaption(str(number), "Calm electronic music", True)],
        )
        for number in (101, 102)
    ]
    await catalog.import_song_describer(
        catalog_pool, SongDescriberDataset(tracks, "agent-test")
    )
    records = await catalog_pool.fetch("SELECT id FROM tracks ORDER BY external_id")
    return catalog_pool, [row["id"] for row in records]


def make_service(steps, **settings):
    pending = deque(steps)
    calls = []

    def respond(messages, info):
        calls.append(messages)
        if not pending:
            pytest.fail("Неожиданный дополнительный запрос к модели")
        step = pending.popleft()
        if isinstance(step, Exception):
            raise step
        name, arguments = step
        if name == "final":
            name = info.output_tools[0].name
        return ModelResponse(
            parts=[ToolCallPart(name, arguments, tool_call_id=str(uuid4()))]
        )

    service = AgentService(
        Settings(_env_file=None, llm_api_key=None, **settings),
        model=FunctionModel(respond),
    )
    return service, calls


def search_steps():
    return [
        ("get_available_tags", {}),
        (
            "search_by_tags",
            {
                "criteria": [
                    {"category": "genre", "tag": "electronic", "mode": "required"},
                    {"category": "mood", "tag": "calm"},
                ],
                "limit": 2,
            },
        ),
        ("final", {"answer": "Найдены два трека", "track_ids": []}),
    ]


async def test_search_uses_tools_and_persists_order(agent_catalog):
    pool, ids = agent_catalog
    service, calls = make_service(search_steps())
    response = await service.chat(
        pool, ChatRequest(message="Найди спокойную электронику")
    )
    assert [track.id for track in response.selection] == ids
    assert [event.name for event in response.tools] == [
        "get_available_tags",
        "search_by_tags",
    ]
    assert response.usage.requests == 3
    assert len(calls) == 3
    assert response.created_playlist is None
    assert (
        await pool.fetchval(
            "SELECT selected_track_ids FROM agent_sessions WHERE id = $1",
            response.session_id,
        )
        == ids
    )
    assert await pool.fetchval("SELECT count(*) FROM agent_turns") == 1


async def test_new_service_continues_session_and_creates_playlist(
    client, agent_catalog, monkeypatch
):
    pool, ids = agent_catalog
    service, _ = make_service(search_steps())
    # Подменяем State целиком: повторный setattr его динамических полей
    # может некорректно восстанавливаться при очистке monkeypatch.
    monkeypatch.setattr(
        app, "state", State({"db_pool": pool, "agent_service": service})
    )
    first = await client.post("/api/v1/agent/chat", json={"message": "Найди музыку"})
    assert first.status_code == 200
    session_id = first.json()["session_id"]
    # Другой экземпляр сервиса имитирует перезапуск процесса приложения.
    restarted, _ = make_service(
        [
            ("set_selection", {"track_ids": [str(ids[1]), str(ids[0])]}),
            ("create_playlist", {"name": "Evening"}),
            ("final", {"answer": "Подборка сохранена", "track_ids": []}),
        ]
    )
    app.state.agent_service = restarted
    second = await client.post(
        "/api/v1/agent/chat",
        json={
            "session_id": session_id,
            "message": "Поменяй порядок и сохрани в Evening",
            "allow_playlist_write": True,
        },
    )
    assert second.status_code == 200
    result = second.json()
    saved = await playlists.get_playlist(pool, UUID(result["created_playlist"]["id"]))
    assert [item.track.id for item in saved.tracks] == [ids[1], ids[0]]
    assert [item.position for item in saved.tracks] == [1, 2]
    assert [track["id"] for track in result["selection"]] == [str(ids[1]), str(ids[0])]


async def prepared_session(agent_catalog):
    pool, ids = agent_catalog
    service, _ = make_service(search_steps())
    first = await service.chat(pool, ChatRequest(message="Найди музыку"))
    return pool, ids, first.session_id


async def test_write_permission_is_checked_in_application(agent_catalog):
    pool, _, session_id = await prepared_session(agent_catalog)
    service, _ = make_service(
        [
            ("create_playlist", {"name": "Forbidden"}),
            ("final", {"answer": "Нужно разрешить запись", "track_ids": []}),
        ]
    )
    response = await service.chat(
        pool,
        ChatRequest(
            message="Сохрани подборку",
            session_id=session_id,
        ),
    )
    assert response.created_playlist is None
    assert response.tools[0].status == "retry"
    assert await pool.fetchval("SELECT count(*) FROM playlists") == 0


async def test_repeated_create_tool_and_request_do_not_duplicate_playlist(
    agent_catalog,
):
    pool, _, session_id = await prepared_session(agent_catalog)
    service, _ = make_service(
        [
            ("create_playlist", {"name": "Evening"}),
            ("create_playlist", {"name": "Evening"}),
            ("final", {"answer": "Сохранено", "track_ids": []}),
        ]
    )
    payload = ChatRequest(
        message="Сохрани",
        session_id=session_id,
        allow_playlist_write=True,
    )
    first = await service.chat(pool, payload)
    cached_service, calls = make_service([])
    cached = await cached_service.chat(pool, payload)
    assert cached == first
    assert not calls
    assert await pool.fetchval("SELECT count(*) FROM playlists") == 1
    with pytest.raises(AgentError) as error:
        await cached_service.chat(
            pool, payload.model_copy(update={"message": "Другое"})
        )
    assert error.value.status_code == 409


async def test_model_failure_rolls_back_playlist_and_turn(agent_catalog):
    pool, ids, session_id = await prepared_session(agent_catalog)
    service, _ = make_service(
        [
            ("create_playlist", {"name": "Rollback"}),
            RuntimeError("test failure after tool"),
        ]
    )
    payload = ChatRequest(
        message="Сохрани",
        session_id=session_id,
        allow_playlist_write=True,
    )
    with pytest.raises(RuntimeError, match="test failure"):
        await service.chat(pool, payload)
    assert await pool.fetchval("SELECT count(*) FROM playlists") == 0
    assert await pool.fetchval("SELECT count(*) FROM agent_turns") == 1
    assert (
        await pool.fetchval(
            "SELECT selected_track_ids FROM agent_sessions WHERE id = $1", session_id
        )
        == ids
    )
    retry, _ = make_service(
        [
            ("create_playlist", {"name": "Rollback"}),
            ("final", {"answer": "Сохранено", "track_ids": []}),
        ]
    )
    await retry.chat(pool, payload)
    assert await pool.fetchval("SELECT count(*) FROM playlists") == 1


async def test_unknown_output_ids_are_retried(agent_catalog):
    pool, ids, session_id = await prepared_session(agent_catalog)
    service, _ = make_service(
        [
            ("final", {"answer": "Найден трек", "track_ids": [str(uuid4())]}),
            ("final", {"answer": "Текущая подборка", "track_ids": []}),
        ]
    )
    response = await service.chat(
        pool, ChatRequest(message="Покажи подборку", session_id=session_id)
    )
    assert [track.id for track in response.selection] == ids


async def test_unknown_tag_retry_does_not_break_transaction(agent_catalog):
    pool, ids = agent_catalog
    service, _ = make_service(
        [
            (
                "search_by_tags",
                {"criteria": [{"category": "genre", "tag": "invented"}]},
            ),
            *search_steps(),
        ]
    )
    response = await service.chat(pool, ChatRequest(message="Найди музыку"))
    assert response.tools[0].status == "retry"
    assert [track.id for track in response.selection] == ids


async def test_empty_search_clears_previous_selection(agent_catalog):
    pool, _, session_id = await prepared_session(agent_catalog)
    service, _ = make_service(
        [
            (
                "search_by_tags",
                {
                    "criteria": [{"category": "genre", "tag": "electronic"}],
                    "exclude_track_ids": [
                        str(track.id)
                        for track in (await catalog.list_tracks(pool)).items
                    ],
                },
            ),
            (
                "final",
                {
                    "answer": "Старая подборка",
                    "track_ids": [
                        str(track.id)
                        for track in (await catalog.list_tracks(pool)).items
                    ],
                },
            ),
            ("final", {"answer": "Результатов нет", "track_ids": []}),
        ]
    )
    response = await service.chat(
        pool, ChatRequest(message="Найди другие", session_id=session_id)
    )
    assert response.selection == []


async def test_budget_and_unknown_session_leave_no_new_state(agent_catalog):
    pool, _ = agent_catalog
    service, _ = make_service(search_steps(), agent_request_limit=1)
    with pytest.raises(AgentError) as error:
        await service.chat(pool, ChatRequest(message="Найди музыку"))
    assert error.value.status_code == 422
    assert await pool.fetchval("SELECT count(*) FROM agent_sessions") == 0
    with pytest.raises(AgentError) as error:
        await service.chat(pool, ChatRequest(message="hello", session_id=uuid4()))
    assert error.value.status_code == 404


async def test_two_sessions_do_not_share_selection(agent_catalog):
    pool, _ = agent_catalog
    await prepared_session(agent_catalog)
    service, _ = make_service(
        [
            ("create_playlist", {"name": "Should not exist"}),
            ("final", {"answer": "Сначала нужна подборка", "track_ids": []}),
        ]
    )
    response = await service.chat(
        pool, ChatRequest(message="Сохрани", allow_playlist_write=True)
    )
    assert response.selection == []
    assert response.created_playlist is None
    assert await pool.fetchval("SELECT count(*) FROM playlists") == 0


async def test_parallel_request_for_same_session_returns_conflict(agent_catalog):
    pool, _, session_id = await prepared_session(agent_catalog)
    service, calls = make_service([])
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.fetchrow(
                "SELECT id FROM agent_sessions WHERE id = $1 FOR UPDATE", session_id
            )
            with pytest.raises(AgentError) as error:
                await service.chat(
                    pool, ChatRequest(message="hello", session_id=session_id)
                )
            assert error.value.status_code == 409
    assert not calls
