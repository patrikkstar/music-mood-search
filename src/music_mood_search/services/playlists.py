"""Сохранение подборок в PostgreSQL с сохранением порядка треков."""

from uuid import UUID, uuid4

import asyncpg

from music_mood_search.playlist_schemas import (
    PlaylistCreate,
    PlaylistDetail,
    PlaylistPage,
    PlaylistSummary,
    PlaylistTrack,
)
from music_mood_search.services.catalog import get_tracks_by_ids


class InvalidPlaylistTracksError(ValueError):
    def __init__(self, missing: list[UUID], not_ready: list[UUID]):
        self.missing = missing
        self.not_ready = not_ready
        super().__init__("В плейлист можно добавить только существующие готовые треки")


async def _read_playlist(
    connection: asyncpg.Connection, playlist_id: UUID
) -> PlaylistDetail | None:
    row = await connection.fetchrow(
        "SELECT * FROM playlists WHERE id = $1", playlist_id
    )
    if row is None:
        return None
    links = await connection.fetch(
        "SELECT track_id, position FROM playlist_tracks "
        "WHERE playlist_id = $1 ORDER BY position",
        playlist_id,
    )
    tracks = await get_tracks_by_ids(connection, [link["track_id"] for link in links])
    return PlaylistDetail(
        **dict(row),
        track_count=len(links),
        tracks=[
            PlaylistTrack(position=link["position"], track=tracks[link["track_id"]])
            for link in links
        ],
    )


async def create_playlist(
    pool: asyncpg.Pool, payload: PlaylistCreate
) -> PlaylistDetail:
    async with pool.acquire() as connection:
        async with connection.transaction():
            rows = await connection.fetch(
                "SELECT id, status FROM tracks WHERE id = ANY($1::uuid[])",
                payload.track_ids,
            )
            found = {row["id"]: row["status"] for row in rows}
            missing = [
                track_id for track_id in payload.track_ids if track_id not in found
            ]
            not_ready = [
                track_id
                for track_id in payload.track_ids
                if track_id in found and found[track_id] != "ready"
            ]
            if missing or not_ready:
                raise InvalidPlaylistTracksError(missing, not_ready)
            playlist_id = uuid4()
            await connection.execute(
                "INSERT INTO playlists (id, name, description) VALUES ($1, $2, $3)",
                playlist_id,
                payload.name,
                payload.description,
            )
            await connection.executemany(
                "INSERT INTO playlist_tracks (playlist_id, track_id, position) "
                "VALUES ($1, $2, $3)",
                [
                    (playlist_id, track_id, position)
                    for position, track_id in enumerate(payload.track_ids, 1)
                ],
            )
            result = await _read_playlist(connection, playlist_id)
    return result


async def get_playlist(pool: asyncpg.Pool, playlist_id: UUID) -> PlaylistDetail | None:
    async with pool.acquire() as connection:
        async with connection.transaction(isolation="repeatable_read", readonly=True):
            return await _read_playlist(connection, playlist_id)


async def list_playlists(
    pool: asyncpg.Pool, *, limit: int = 20, offset: int = 0
) -> PlaylistPage:
    async with pool.acquire() as connection:
        async with connection.transaction(isolation="repeatable_read", readonly=True):
            total = await connection.fetchval("SELECT count(*) FROM playlists")
            rows = await connection.fetch(
                """
                SELECT p.*, (SELECT count(*) FROM playlist_tracks pt
                    WHERE pt.playlist_id = p.id) AS track_count
                FROM playlists p ORDER BY p.created_at DESC, p.id
                LIMIT $1 OFFSET $2
                """,
                limit,
                offset,
            )
    return PlaylistPage(
        items=[PlaylistSummary.model_validate(dict(row)) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )
