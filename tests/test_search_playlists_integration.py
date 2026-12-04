"""Поиск и сохранение подборок на реальном PostgreSQL в изолированной схеме."""

from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio

from music_mood_search.app import app
from music_mood_search.playlist_schemas import PlaylistCreate
from music_mood_search.services import catalog, playlists
from music_mood_search.song_describer import (
    ImportedCaption,
    ImportedTrack,
    SongDescriberDataset,
)


@pytest_asyncio.fixture
async def search_catalog(catalog_pool, monkeypatch):
    rows = [
        ("101", {"genre": ["electronic"], "mood": ["calm"], "instrument": ["piano"]}),
        (
            "102",
            {"genre": ["electronic"], "mood": ["energetic"], "instrument": ["guitar"]},
        ),
        ("103", {"genre": ["electronic"], "mood": ["calm"], "instrument": ["guitar"]}),
        ("104", {"genre": ["rock"], "mood": ["calm"], "instrument": ["piano"]}),
        ("105", {"genre": ["electronic"], "mood": ["pending_only"]}),
        ("106", {"genre": ["electronic"]}),
        ("107", {"genre": ["electronic"], "mood": ["calm"], "instrument": ["piano"]}),
    ]
    dataset = SongDescriberDataset(
        [
            ImportedTrack(
                external_id=external_id,
                artist_external_id="1",
                album_external_id="1",
                duration=180,
                source_tags=tags,
                tags=tags,
                descriptions=[ImportedCaption(external_id, "Music description", True)],
            )
            for external_id, tags in rows
        ],
        "test-v1",
    )
    await catalog.import_song_describer(catalog_pool, dataset)
    await catalog_pool.execute(
        "UPDATE tracks SET status = 'pending' WHERE external_id = '105'"
    )
    records = await catalog_pool.fetch("SELECT id, external_id FROM tracks")
    ids = {row["external_id"]: row["id"] for row in records}
    await catalog_pool.executemany(
        "INSERT INTO track_tags VALUES ($1, $2, $3, 0.8, 'mlflow', $4)",
        [
            (ids["106"], "mood", "energetic", "models:/music-tagger/6"),
            (ids["106"], "mood", "dark", "models:/music-tagger/7"),
            (ids["106"], "genre", "jazz", "models:/music-tagger/6"),
            (ids["102"], "mood", "calm", "models:/music-tagger/6"),
        ],
    )
    monkeypatch.setattr(app.state, "db_pool", catalog_pool, raising=False)
    return catalog_pool, ids


def required_electronic():
    return {"category": "genre", "tag": "electronic", "mode": "required"}


async def test_weighted_ranking_and_stable_ties(client, search_catalog):
    payload = {
        "criteria": [
            required_electronic(),
            {"category": "mood", "tag": "calm", "weight": 2},
            {"category": "instrument", "tag": "piano", "weight": 1},
        ],
        "limit": 2,
    }
    response = await client.post("/api/v1/tracks/search", json=payload)
    assert response.status_code == 200
    page = response.json()
    assert page["total"] == 5
    assert [hit["track"]["external_id"] for hit in page["items"]] == ["101", "107"]
    assert [hit["score"] for hit in page["items"]] == [1, 1]
    assert len(page["items"][0]["matched_criteria"]) == 3
    response = await client.post("/api/v1/tracks/search", json=dict(payload, offset=2))
    assert [hit["track"]["external_id"] for hit in response.json()["items"]] == [
        "103",
        "102",
    ]
    assert response.json()["items"][0]["score"] == pytest.approx(0.75)
    response = await client.post(
        "/api/v1/tracks/search", json=dict(payload, offset=100)
    )
    assert response.json()["items"] == []
    assert response.json()["total"] == 5


async def test_all_required_tags_and_track_exclusions(client, search_catalog):
    _, ids = search_catalog
    payload = {
        "criteria": [
            required_electronic(),
            {"category": "mood", "tag": "calm", "mode": "required"},
            {"category": "instrument", "tag": "guitar", "mode": "exclude"},
        ],
        "exclude_track_ids": [str(ids["101"])],
    }
    page = (await client.post("/api/v1/tracks/search", json=payload)).json()
    assert [hit["track"]["external_id"] for hit in page["items"]] == ["107"]


async def test_preferred_tags_do_not_return_unrelated_tracks(client, search_catalog):
    payload = {"criteria": [{"category": "mood", "tag": "calm"}]}
    page = (await client.post("/api/v1/tracks/search", json=payload)).json()
    assert [hit["track"]["external_id"] for hit in page["items"]] == [
        "101",
        "103",
        "104",
        "107",
    ]


async def test_exclusion_does_not_treat_missing_label_as_proof(client, search_catalog):
    payload = {
        "criteria": [
            required_electronic(),
            {"category": "instrument", "tag": "guitar", "mode": "exclude"},
        ]
    }
    page = (await client.post("/api/v1/tracks/search", json=payload)).json()
    # У 106 инструменты не размечены: он остаётся, но это не гарантия отсутствия гитары.
    assert [hit["track"]["external_id"] for hit in page["items"]] == [
        "101",
        "106",
        "107",
    ]
    response = await client.post(
        "/api/v1/tracks/search",
        json={"criteria": [{"category": "genre", "tag": "rock", "mode": "exclude"}]},
    )
    assert response.json()["total"] == 5
    assert all(hit["score"] == 1 for hit in response.json()["items"])


async def test_empty_query_and_no_matches(client, search_catalog):
    response = await client.post("/api/v1/tracks/search", json={})
    assert response.json()["total"] == 6
    response = await client.post(
        "/api/v1/tracks/search",
        json={
            "criteria": [
                {"category": "genre", "tag": "rock", "mode": "required"},
                {"category": "mood", "tag": "energetic", "mode": "required"},
            ]
        },
    )
    assert response.json()["items"] == []
    assert response.json()["total"] == 0


async def test_model_fallback_is_explicit_and_respects_human_categories(
    client, search_catalog
):
    payload = {"criteria": [{"category": "mood", "tag": "energetic"}]}
    result = (await client.post("/api/v1/tracks/search", json=payload)).json()
    assert [hit["track"]["external_id"] for hit in result["items"]] == ["102"]
    model_uri = "models:/music-tagger/6"
    result = (
        await client.post(
            "/api/v1/tracks/search", json=dict(payload, model_uri=model_uri)
        )
    ).json()
    assert [hit["track"]["external_id"] for hit in result["items"]] == ["102", "106"]
    tags = (await client.get("/api/v1/tags", params={"model_uri": model_uri})).json()
    assert "dark" not in tags["mood"]
    assert "jazz" not in tags["genre"]
    assert "pending_only" not in tags["mood"]
    payload = {
        "criteria": [{"category": "mood", "tag": "calm"}],
        "model_uri": model_uri,
    }
    result = (await client.post("/api/v1/tracks/search", json=payload)).json()
    assert "102" not in [hit["track"]["external_id"] for hit in result["items"]]


@pytest.mark.parametrize(
    "payload",
    [
        {"criteria": [{"category": "genre", "tag": "invented"}]},
        {"criteria": [{"category": "mood/theme", "tag": "calm"}]},
        {"criteria": [dict(required_electronic(), weight=0)]},
        {
            "criteria": [
                required_electronic(),
                dict(required_electronic(), mode="exclude"),
            ]
        },
        {"limit": 101},
        {"offset": -1},
        {"model_uri": "models:/music-tagger@champion"},
    ],
)
async def test_invalid_search_requests_return_422(client, search_catalog, payload):
    assert (await client.post("/api/v1/tracks/search", json=payload)).status_code == 422


async def test_create_playlist_from_search_preserves_order(client, search_catalog):
    pool, _ = search_catalog
    hits = (
        await client.post(
            "/api/v1/tracks/search",
            json={"criteria": [required_electronic()], "limit": 3},
        )
    ).json()["items"]
    track_ids = [hit["track"]["id"] for hit in reversed(hits)]
    response = await client.post(
        "/api/v1/playlists",
        json={
            "name": " Evening ",
            "description": "Test playlist",
            "track_ids": track_ids,
        },
    )
    assert response.status_code == 201
    playlist = response.json()
    assert playlist["name"] == "Evening"
    assert playlist["track_count"] == 3
    assert [item["position"] for item in playlist["tracks"]] == [1, 2, 3]
    assert [item["track"]["id"] for item in playlist["tracks"]] == track_ids
    saved = await client.get(f"/api/v1/playlists/{playlist['id']}")
    assert saved.json() == playlist
    assert await pool.fetchval("SELECT count(*) FROM playlist_tracks") == 3
    page = (await client.get("/api/v1/playlists?limit=1")).json()
    assert page["total"] == 1
    assert page["items"][0]["track_count"] == 3
    assert (await client.get("/api/v1/playlists?offset=1")).json()["items"] == []


async def test_missing_or_pending_tracks_leave_no_playlist(client, search_catalog):
    pool, ids = search_catalog
    missing = str(uuid4())
    response = await client.post(
        "/api/v1/playlists",
        json={
            "name": "Invalid",
            "track_ids": [str(ids["101"]), missing, str(ids["105"])],
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"]["missing_track_ids"] == [missing]
    assert response.json()["detail"]["not_ready_track_ids"] == [str(ids["105"])]
    assert await pool.fetchval("SELECT count(*) FROM playlists") == 0


async def test_shared_tracks_are_not_copied_or_deleted_with_playlist(
    client, search_catalog
):
    pool, ids = search_catalog
    payload = {"name": "Evening", "track_ids": [str(ids["101"])]}
    first = (await client.post("/api/v1/playlists", json=payload)).json()
    second = (await client.post("/api/v1/playlists", json=payload)).json()
    assert first["id"] != second["id"]
    assert await pool.fetchval("SELECT count(*) FROM tracks") == 7
    with pytest.raises(asyncpg.ForeignKeyViolationError):
        await pool.execute("DELETE FROM tracks WHERE id = $1", ids["101"])
    await pool.execute("DELETE FROM playlists WHERE id = $1", first["id"])
    assert await pool.fetchval("SELECT count(*) FROM playlist_tracks") == 1
    assert await pool.fetchval("SELECT count(*) FROM tracks") == 7


async def test_database_failure_rolls_back_playlist_header_and_items(search_catalog):
    pool, ids = search_catalog
    await pool.execute("""
        CREATE FUNCTION fail_second_item() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF NEW.position = 2 THEN RAISE EXCEPTION 'test failure'; END IF;
            RETURN NEW;
        END $$;
        CREATE TRIGGER fail_second_item BEFORE INSERT ON playlist_tracks
            FOR EACH ROW EXECUTE FUNCTION fail_second_item();
    """)
    with pytest.raises(asyncpg.RaiseError):
        await playlists.create_playlist(
            pool, PlaylistCreate(name="Rollback", track_ids=[ids["101"], ids["102"]])
        )
    assert await pool.fetchval("SELECT count(*) FROM playlists") == 0
    assert await pool.fetchval("SELECT count(*) FROM playlist_tracks") == 0


async def test_playlist_validation_and_not_found(client, search_catalog):
    _, ids = search_catalog
    for payload in (
        {"name": " ", "track_ids": [str(ids["101"])]},
        {"name": "Duplicate", "track_ids": [str(ids["101"])] * 2},
        {"name": "Empty", "track_ids": []},
    ):
        assert (await client.post("/api/v1/playlists", json=payload)).status_code == 422
    assert (await client.get(f"/api/v1/playlists/{uuid4()}")).status_code == 404
    assert (await client.get("/api/v1/playlists/not-uuid")).status_code == 422
    assert (await client.get("/api/v1/playlists?limit=101")).status_code == 422
