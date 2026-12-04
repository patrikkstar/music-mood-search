"""Проверки пользовательских критериев и состава плейлиста."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from music_mood_search.catalog_schemas import TagCriterion, TagSearchRequest
from music_mood_search.playlist_schemas import PlaylistCreate


@pytest.mark.parametrize("weight", [0, -1, 101, float("nan"), float("inf")])
def test_invalid_weights_are_rejected(weight):
    with pytest.raises(ValidationError):
        TagCriterion(category="mood", tag="calm", weight=weight)


def test_tag_normalization_and_conflicting_criteria():
    assert TagCriterion(category="mood", tag=" Calm ").tag == "calm"
    with pytest.raises(ValidationError):
        TagSearchRequest(
            criteria=[
                TagCriterion(category="mood", tag="calm", mode="required"),
                TagCriterion(category="mood", tag="calm", mode="exclude"),
            ]
        )
    with pytest.raises(ValidationError):
        TagCriterion(category="mood", tag="  ")


def test_playlist_name_and_duplicate_tracks():
    track_id = uuid4()
    payload = PlaylistCreate(name=" Evening ", track_ids=[track_id])
    assert payload.name == "Evening"
    with pytest.raises(ValidationError):
        PlaylistCreate(name=" ", track_ids=[track_id])
    with pytest.raises(ValidationError):
        PlaylistCreate(name="Evening", track_ids=[track_id, track_id])
    with pytest.raises(ValidationError):
        PlaylistCreate(name="Evening", track_ids=[])
