"""Работа с каталогом: общие функции для API и инструментов агента."""

import json
from uuid import UUID, uuid4

import asyncpg

from music_mood_search.catalog_schemas import CatalogPage, CatalogTrack
from music_mood_search.song_describer import SOURCE, SongDescriberDataset

TRACK_SELECT = """
    SELECT t.*,
        COALESCE((SELECT jsonb_agg(jsonb_build_object(
            'category', category, 'tag', tag, 'score', score,
            'annotation_source', annotation_source,
            'annotation_version', annotation_version
        ) ORDER BY category, tag, annotation_source, annotation_version)
        FROM track_tags WHERE track_id = t.id), '[]'::jsonb) AS tags,
        COALESCE((SELECT jsonb_agg(jsonb_build_object(
            'description', description, 'source', source,
            'external_id', external_id, 'is_valid_subset', is_valid_subset,
            'source_version', source_version
        ) ORDER BY source, external_id)
        FROM track_descriptions WHERE track_id = t.id), '[]'::jsonb) AS descriptions
    FROM tracks t
"""

# ML-теги выбранной версии дополняют только категории без человеческой разметки.
EFFECTIVE_TAGS_CTE = """
    WITH effective_tags AS (
        SELECT DISTINCT tt.track_id, tt.category, tt.tag
        FROM track_tags tt JOIN tracks t ON t.id = tt.track_id
        WHERE t.status = 'ready' AND (
            tt.annotation_source = 'song_describer'
            OR (tt.annotation_source = 'mlflow' AND tt.annotation_version = $1
                AND NOT EXISTS (
                    SELECT 1 FROM track_tags human
                    WHERE human.track_id = tt.track_id
                        AND human.category = tt.category
                        AND human.annotation_source = 'song_describer'
                ))
        )
    )
"""


def track_from_record(row: asyncpg.Record) -> CatalogTrack:
    data = dict(row)
    for key in ("tags", "descriptions", "source_tags"):
        if isinstance(data[key], str):
            data[key] = json.loads(data[key])
    return CatalogTrack.model_validate(data)


async def list_tracks(
    pool: asyncpg.Pool, *, limit: int = 20, offset: int = 0
) -> CatalogPage:
    async with pool.acquire() as connection:
        async with connection.transaction(isolation="repeatable_read", readonly=True):
            total = await connection.fetchval(
                "SELECT count(*) FROM tracks WHERE status = 'ready'"
            )
            rows = await connection.fetch(
                TRACK_SELECT
                + """
                WHERE t.status = 'ready'
                ORDER BY t.source, t.external_id, t.id LIMIT $1 OFFSET $2
                """,
                limit,
                offset,
            )
    return CatalogPage(
        items=[track_from_record(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


async def get_track(pool: asyncpg.Pool, track_id: UUID) -> CatalogTrack | None:
    row = await pool.fetchrow(TRACK_SELECT + " WHERE t.id = $1", track_id)
    return track_from_record(row) if row else None


async def get_tracks_by_ids(
    db: asyncpg.Pool | asyncpg.Connection, track_ids: list[UUID]
) -> dict[UUID, CatalogTrack]:
    if not track_ids:
        return {}
    rows = await db.fetch(TRACK_SELECT + " WHERE t.id = ANY($1::uuid[])", track_ids)
    return {row["id"]: track_from_record(row) for row in rows}


async def get_available_tags(
    pool: asyncpg.Pool | asyncpg.Connection, model_uri: str | None = None
) -> dict[str, list[str]]:
    result = {category: [] for category in ("genre", "instrument", "mood", "theme")}
    rows = await pool.fetch(
        EFFECTIVE_TAGS_CTE
        + """
        SELECT DISTINCT category, tag FROM effective_tags ORDER BY category, tag
        """,
        model_uri,
    )
    for row in rows:
        result[row["category"]].append(row["tag"])
    return result


async def import_song_describer(
    pool: asyncpg.Pool, dataset: SongDescriberDataset
) -> None:
    """Обновляет разметку Song Describer, сохраняя ID треков и ML-предсказания.

    Весь датасет загружается одной транзакцией. Одновременные импорты выполняются
    по очереди, а API видит только зафиксированные данные. Разметка других
    источников и треки, отсутствующие в новом файле, не удаляются.
    """
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock(72401981)")
            for track in dataset.tracks:
                track_id = await connection.fetchval(
                    """
                    INSERT INTO tracks (
                        id, source, external_id, artist_external_id,
                        album_external_id, duration, source_url, status,
                        annotation_source, annotation_version, source_tags
                    ) VALUES (
                        $1, 'jamendo', $2, $3, $4, $5, $6, 'ready', $7, $8, $9::jsonb
                    ) ON CONFLICT (source, external_id) DO UPDATE SET
                        artist_external_id = EXCLUDED.artist_external_id,
                        album_external_id = EXCLUDED.album_external_id,
                        duration = EXCLUDED.duration,
                        status = EXCLUDED.status,
                        annotation_source = EXCLUDED.annotation_source,
                        annotation_version = EXCLUDED.annotation_version,
                        source_tags = EXCLUDED.source_tags,
                        updated_at = NOW()
                    RETURNING id
                    """,
                    uuid4(),
                    track.external_id,
                    track.artist_external_id,
                    track.album_external_id,
                    track.duration,
                    f"https://www.jamendo.com/track/{track.external_id}",
                    SOURCE,
                    dataset.version,
                    json.dumps(track.source_tags),
                )
                await connection.execute(
                    "DELETE FROM track_tags WHERE track_id = $1 "
                    "AND annotation_source = $2",
                    track_id,
                    SOURCE,
                )
                tags = [
                    (track_id, category, tag, SOURCE, dataset.version)
                    for category, values in track.tags.items()
                    for tag in values
                ]
                if tags:
                    await connection.executemany(
                        """
                        INSERT INTO track_tags (
                            track_id, category, tag, annotation_source,
                            annotation_version
                        ) VALUES ($1, $2, $3, $4, $5)
                        """,
                        tags,
                    )
                await connection.execute(
                    "DELETE FROM track_descriptions WHERE track_id = $1 "
                    "AND source = $2",
                    track_id,
                    SOURCE,
                )
                await connection.executemany(
                    """
                    INSERT INTO track_descriptions (
                        track_id, source, external_id, description,
                        is_valid_subset, source_version
                    ) VALUES ($1, $2, $3, $4, $5, $6)
                    """,
                    [
                        (
                            track_id,
                            SOURCE,
                            caption.external_id,
                            caption.text,
                            caption.is_valid_subset,
                            dataset.version,
                        )
                        for caption in track.descriptions
                    ],
                )
