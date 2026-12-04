"""Зависимости одного запуска и ограничения общего LLM-шлюза."""

import asyncio
import json
import math
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic
from uuid import UUID

import asyncpg

from music_mood_search.agent.errors import AgentError
from music_mood_search.agent.schemas import ToolEvent
from music_mood_search.catalog_schemas import CatalogTrack
from music_mood_search.playlist_schemas import PlaylistDetail


class RequestLimiter:
    """Скользящее окно запросов в одном процессе API, включая неудачные попытки."""

    def __init__(self, limit: int, clock=monotonic):
        self.limit = limit
        self.clock = clock
        self.started: deque[float] = deque()

    def reserve(self) -> None:
        now = self.clock()
        while self.started and now - self.started[0] >= 60:
            self.started.popleft()
        if len(self.started) >= self.limit:
            retry_after = max(1, math.ceil(60 - (now - self.started[0])))
            raise AgentError(429, "Достигнут лимит запросов к LLM", retry_after)
        self.started.append(now)


class SessionDatabase:
    """Передаёт сервисам соединение и внешнюю транзакцию запуска агента.

    Внутренние транзакции сервисов становятся savepoint. Инструменты используют
    соединение последовательно, чтобы не пересекались запросы asyncpg.
    """

    def __init__(self, connection: asyncpg.Connection):
        self.connection = connection

    @asynccontextmanager
    async def acquire(self):
        yield self.connection

    async def fetch(self, *args):
        return await self.connection.fetch(*args)

    async def fetchrow(self, *args):
        return await self.connection.fetchrow(*args)


@dataclass
class AgentDeps:
    db: SessionDatabase
    session_id: UUID
    selected_ids: list[UUID]
    known_tracks: dict[UUID, CatalogTrack]
    allow_playlist_write: bool
    model_uri: str | None
    limiter: RequestLimiter
    max_context_bytes: int
    tool_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    events: list[ToolEvent] = field(default_factory=list)
    created_playlist: PlaylistDetail | None = None
    create_arguments: tuple | None = None


def trim_turns(
    turns: list[list[dict]], max_turns: int, max_bytes: int
) -> list[list[dict]]:
    """Удаляет старые запуски целиком, сохраняя пары вызовов и ответов tools."""
    selected = turns[-max_turns:]
    while selected and len(json.dumps(selected).encode("utf-8")) > max_bytes:
        selected = selected[1:]
    return selected


def track_payload(track: CatalogTrack, model_uri: str | None = None) -> dict:
    """В контекст попадает краткая карточка, а не весь объект каталога."""
    human_categories = {
        tag.category for tag in track.tags if tag.annotation_source == "song_describer"
    }
    tags = [
        tag
        for tag in track.tags
        if tag.annotation_source == "song_describer"
        or (
            tag.annotation_source == "mlflow"
            and model_uri is not None
            and tag.annotation_version == model_uri
            and tag.category not in human_categories
        )
    ]
    descriptions = sorted(
        track.descriptions, key=lambda item: item.is_valid_subset is not True
    )
    return {
        "id": str(track.id),
        "title": track.title,
        "artist_name": track.artist_name,
        "duration": track.duration,
        "source_url": track.source_url,
        "tags": [
            {
                "category": tag.category,
                "tag": tag.tag,
                "score": tag.score,
                "source": tag.annotation_source,
                "version": tag.annotation_version,
            }
            for tag in tags
        ],
        "description": descriptions[0].description[:300] if descriptions else None,
    }
