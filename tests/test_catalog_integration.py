"""Интеграционные тесты каталога на PostgreSQL.

Адрес БД задаётся через CATALOG_TEST_DATABASE_URL. Каждый тест создаёт отдельную
временную схему, чтобы не менять данные каталога приложения.
"""

import asyncio
import os
from uuid import uuid4

import asyncpg
import pytest

from music_mood_search.app import app
from music_mood_search.services import catalog
from music_mood_search.services.audio_index import save_audio_index
from music_mood_search.song_describer import (
    ImportedCaption,
    ImportedTrack,
    SongDescriberDataset,
)
from tests.fakes import PREDICTION
from training.common import EMBEDDING_CONTRACT

pytestmark = pytest.mark.skipif(
    not os.getenv("CATALOG_TEST_DATABASE_URL"),
    reason="Set CATALOG_TEST_DATABASE_URL to test against PostgreSQL",
)


@pytest.fixture
def dataset():
    return SongDescriberDataset(
        [
            ImportedTrack(
                "226",
                "14",
                "31",
                222.8,
                {"genre": ["ambient"], "mood/theme": ["hopeful"]},
                {"genre": ["ambient"], "mood": ["calm"]},
                [
                    ImportedCaption("1", "Quiet piano", True),
                    ImportedCaption("2", "Soft melody", None),
                ],
            ),
            ImportedTrack(
                "3112",
                "286",
                "485",
                341.0,
                {"genre": ["rock"]},
                {"genre": ["rock"]},
                [ImportedCaption("3", "Energetic guitar", False)],
            ),
        ],
        "test-source-version",
    )


async def test_concurrent_reimports_are_idempotent(catalog_pool, dataset):
    await catalog.import_song_describer(catalog_pool, dataset)
    before = await catalog.list_tracks(catalog_pool)
    await asyncio.gather(
        catalog.import_song_describer(catalog_pool, dataset),
        catalog.import_song_describer(catalog_pool, dataset),
    )
    after = await catalog.list_tracks(catalog_pool)
    assert after == before
    assert after.total == 2
    assert after.items[0].title is None
    assert after.items[0].artist_name is None
    assert after.items[0].source_tags["mood/theme"] == ["hopeful"]
    assert await catalog_pool.fetchval("SELECT count(*) FROM track_tags") == 3
    assert await catalog_pool.fetchval("SELECT count(*) FROM track_descriptions") == 3


async def test_reimport_preserves_ml_tags_and_enriched_names(catalog_pool, dataset):
    await catalog.import_song_describer(catalog_pool, dataset)
    track_id = await catalog_pool.fetchval(
        "SELECT id FROM tracks WHERE external_id = '226'"
    )
    await catalog_pool.execute(
        "INSERT INTO track_tags VALUES ($1, 'genre', 'jazz', 0.6, 'ml', 'model-v6')",
        track_id,
    )
    await catalog_pool.execute(
        "UPDATE tracks SET title = 'Verified title' WHERE id = $1", track_id
    )
    dataset.version = "updated-source"
    dataset.tracks[0].tags["genre"] = ["electronic"]
    dataset.tracks[0].descriptions.pop()
    await catalog.import_song_describer(catalog_pool, dataset)
    track = await catalog.get_track(catalog_pool, track_id)
    assert track.title == "Verified title"
    assert len(track.descriptions) == 1
    assert {(tag.tag, tag.annotation_version) for tag in track.tags} == {
        ("electronic", "updated-source"),
        ("calm", "updated-source"),
        ("jazz", "model-v6"),
    }


async def test_partial_failure_rolls_back_entire_import(catalog_pool, dataset):
    await catalog.import_song_describer(catalog_pool, dataset)
    before = await catalog.list_tracks(catalog_pool)
    dataset.tracks[0].descriptions[0].text = "Should never be committed"
    dataset.tracks[1].duration = -1
    with pytest.raises(asyncpg.CheckViolationError):
        await catalog.import_song_describer(catalog_pool, dataset)
    assert await catalog.list_tracks(catalog_pool) == before


async def test_read_apis_only_list_ready_tracks(
    client, monkeypatch, catalog_pool, dataset
):
    monkeypatch.setattr(app.state, "db_pool", catalog_pool, raising=False)
    await catalog.import_song_describer(catalog_pool, dataset)
    await catalog_pool.execute(
        "UPDATE tracks SET status = 'pending' WHERE external_id = '3112'"
    )
    response = await client.get("/api/v1/tracks?limit=1")
    assert response.status_code == 200
    page = response.json()
    assert page["total"] == 1
    track_id = page["items"][0]["id"]
    details = await client.get(f"/api/v1/tracks/{track_id}")
    assert details.json() == page["items"][0]
    assert (await client.get("/api/v1/tags")).json() == {
        "genre": ["ambient"],
        "instrument": [],
        "mood": ["calm"],
        "theme": [],
    }
    assert (await client.get("/api/v1/tracks?offset=1")).json()["items"] == []
    assert (await client.get("/api/v1/tracks?limit=101")).status_code == 422
    assert (await client.get("/api/v1/tracks?offset=-1")).status_code == 422
    assert (await client.get(f"/api/v1/tracks/{uuid4()}")).status_code == 404
    assert (await client.get("/api/v1/tracks/not-a-uuid")).status_code == 422


async def test_database_unavailable_returns_503(client, monkeypatch):
    monkeypatch.setattr(app.state, "db_pool", None, raising=False)
    assert (await client.get("/api/v1/tracks")).status_code == 503


@pytest.fixture
def audio_entry():
    return {
        "external_id": "226",
        "embedding": [0.5] * 1280,
        "embedding_contract": EMBEDDING_CONTRACT,
        "graph_sha256": "a" * 64,
        "audio_sha256": "b" * 64,
        "model_uri": "models:/music-tagger/6",
        "prediction": PREDICTION,
    }


async def test_audio_index_is_idempotent_and_preserves_human_tags(
    catalog_pool,
    dataset,
    audio_entry,
):
    await catalog.import_song_describer(catalog_pool, dataset)
    before = await catalog.list_tracks(catalog_pool)
    assert await save_audio_index(catalog_pool, [audio_entry]) == 1
    assert await save_audio_index(catalog_pool, [audio_entry]) == 1
    assert await catalog_pool.fetchval("SELECT count(*) FROM track_embeddings") == 1
    assert (
        await catalog_pool.fetchval(
            "SELECT count(*) FROM track_tags WHERE annotation_source = 'song_describer'"
        )
        == 3
    )
    assert await catalog_pool.fetchval(
        "SELECT count(*) FROM track_tags WHERE annotation_source = 'mlflow'"
    ) == sum(len(values) for values in PREDICTION.values())
    row = await catalog_pool.fetchrow("SELECT * FROM track_embeddings")
    assert len(row["embedding"]) == 1280
    assert row["audio_sha256"] == "b" * 64
    # Повторный импорт человеческой разметки не удаляет ML-предсказания.
    await catalog.import_song_describer(catalog_pool, dataset)
    after = await catalog.list_tracks(catalog_pool)
    assert after.items[0].id == before.items[0].id
    assert after.items[0].descriptions == before.items[0].descriptions
    assert any(
        tag.annotation_version == "models:/music-tagger/6"
        for tag in after.items[0].tags
    )


async def test_unknown_track_rolls_back_audio_index(catalog_pool, dataset, audio_entry):
    await catalog.import_song_describer(catalog_pool, dataset)
    missing = dict(audio_entry, external_id="999999999")
    with pytest.raises(ValueError, match="ещё не импортирован"):
        await save_audio_index(catalog_pool, [audio_entry, missing])
    assert await catalog_pool.fetchval("SELECT count(*) FROM track_embeddings") == 0
    assert (
        await catalog_pool.fetchval(
            "SELECT count(*) FROM track_tags WHERE annotation_source = 'mlflow'"
        )
        == 0
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("graph_sha256", "invalid"),
        ("audio_sha256", "invalid"),
        ("model_uri", "models:/music-tagger@champion"),
        ("embedding_contract", {"dim": 1280}),
    ],
)
async def test_invalid_provenance_is_rejected(catalog_pool, audio_entry, field, value):
    audio_entry[field] = value
    with pytest.raises(ValueError):
        await save_audio_index(catalog_pool, [audio_entry])
    assert await catalog_pool.fetchval("SELECT count(*) FROM track_embeddings") == 0
