from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TagCategory = Literal["genre", "instrument", "mood", "theme"]
MODEL_URI_PATTERN = r"^models:/[^/@\s]+/[1-9][0-9]*$"


class CatalogTag(BaseModel):
    category: TagCategory
    tag: str
    score: float | None
    annotation_source: str
    annotation_version: str


class CatalogDescription(BaseModel):
    description: str
    source: str
    external_id: str
    is_valid_subset: bool | None
    source_version: str


class CatalogTrack(BaseModel):
    id: UUID
    source: str
    external_id: str
    title: str | None
    artist_name: str | None
    artist_external_id: str | None
    duration: float
    source_url: str
    status: str
    annotation_source: str
    annotation_version: str
    source_tags: dict[str, list[str]]
    tags: list[CatalogTag]
    descriptions: list[CatalogDescription]


class CatalogPage(BaseModel):
    items: list[CatalogTrack]
    total: int
    limit: int
    offset: int


class TagCriterion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: TagCategory
    tag: str = Field(min_length=1, max_length=100)
    mode: Literal["required", "preferred", "exclude"] = "preferred"
    weight: float = Field(default=1.0, gt=0, le=100, allow_inf_nan=False)

    @field_validator("tag")
    @classmethod
    def normalize_tag(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("Тег не должен быть пустым")
        return value


class TagSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    criteria: list[TagCriterion] = Field(default_factory=list, max_length=32)
    exclude_track_ids: list[UUID] = Field(default_factory=list, max_length=1000)
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    # Без явной версии поиск использует только исходную разметку.
    model_uri: str | None = Field(default=None, pattern=MODEL_URI_PATTERN)

    @model_validator(mode="after")
    def check_criteria(self):
        keys = [(item.category, item.tag) for item in self.criteria]
        if len(keys) != len(set(keys)):
            raise ValueError("Один тег не должен повторяться в критериях")
        return self


class TagSearchHit(BaseModel):
    track: CatalogTrack
    score: float
    matched_criteria: list[TagCriterion]


class TagSearchPage(BaseModel):
    items: list[TagSearchHit]
    total: int
    limit: int
    offset: int
    model_uri: str | None
