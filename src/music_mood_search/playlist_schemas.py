"""Запросы и ответы API плейлистов."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from music_mood_search.catalog_schemas import CatalogTrack


class PlaylistCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    track_ids: list[UUID] = Field(min_length=1, max_length=1000)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Название плейлиста не должно быть пустым")
        return value

    @field_validator("track_ids")
    @classmethod
    def unique_tracks(cls, value: list[UUID]) -> list[UUID]:
        if len(value) != len(set(value)):
            raise ValueError("Треки в плейлисте не должны повторяться")
        return value


class PlaylistSummary(BaseModel):
    id: UUID
    name: str
    description: str
    created_at: datetime
    track_count: int


class PlaylistTrack(BaseModel):
    position: int
    track: CatalogTrack


class PlaylistDetail(PlaylistSummary):
    tracks: list[PlaylistTrack]


class PlaylistPage(BaseModel):
    items: list[PlaylistSummary]
    total: int
    limit: int
    offset: int
