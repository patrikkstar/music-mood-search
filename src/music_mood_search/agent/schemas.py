from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from music_mood_search.catalog_schemas import MODEL_URI_PATTERN, CatalogTrack
from music_mood_search.playlist_schemas import PlaylistSummary


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "message": "Подбери пять спокойных электронных треков",
                    "allow_playlist_write": False,
                }
            ]
        },
    )

    message: str = Field(min_length=1, max_length=4000)
    session_id: UUID | None = Field(
        default=None,
        description="ID предыдущего ответа; без него создаётся новая сессия",
    )
    request_id: UUID = Field(
        default_factory=uuid4,
        description="Новый UUID для сообщения; прежний UUID для повтора запроса",
    )
    allow_playlist_write: bool = Field(
        default=False, description="Разрешить сохранение плейлиста в этом запросе"
    )
    model_uri: str | None = Field(default=None, pattern=MODEL_URI_PATTERN)

    @field_validator("message")
    @classmethod
    def check_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Сообщение не должно быть пустым")
        return value


class AgentReply(BaseModel):
    answer: str = Field(
        min_length=1, max_length=6000, description="Ответ пользователю по-русски"
    )
    track_ids: list[UUID] = Field(
        default_factory=list,
        max_length=10,
        description="UUID полученных треков в итоговом порядке; [] сохраняет подборку",
    )


class ToolEvent(BaseModel):
    name: str
    status: Literal["ok", "retry", "error"]
    duration_ms: float


class AgentUsage(BaseModel):
    requests: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class ChatResponse(BaseModel):
    session_id: UUID
    request_id: UUID
    answer: str
    selection: list[CatalogTrack]
    created_playlist: PlaylistSummary | None = None
    usage: AgentUsage
    tools: list[ToolEvent]
