"""Поиск по тегам: фильтрация и ранжирование без обращения к LLM."""

import json

import asyncpg

from music_mood_search.catalog_schemas import (
    TagCriterion,
    TagSearchHit,
    TagSearchPage,
    TagSearchRequest,
)
from music_mood_search.services.catalog import (
    EFFECTIVE_TAGS_CTE,
    get_available_tags,
    get_tracks_by_ids,
)


class UnknownTagsError(ValueError):
    def __init__(self, criteria: list[TagCriterion]):
        self.criteria = criteria
        super().__init__("В критериях указаны неизвестные теги")


# Обязательные критерии проверяются все, исключаемые — по наличию разметки.
# Вес влияет на ранжирование положительных критериев, а не на фильтрацию.
RANKING_CTE = (
    EFFECTIVE_TAGS_CTE
    + """
    , criteria AS (
        SELECT * FROM jsonb_to_recordset($2::jsonb)
        AS c(category text, tag text, mode text, weight double precision)
    ), ranked AS (
        SELECT t.id, t.source, t.external_id,
            COALESCE((
                SELECT sum(c.weight) FROM criteria c
                WHERE c.mode <> 'exclude' AND EXISTS (
                    SELECT 1 FROM effective_tags et WHERE et.track_id = t.id
                        AND et.category = c.category AND et.tag = c.tag
                )
            ) / NULLIF((SELECT sum(weight) FROM criteria WHERE mode <> 'exclude'), 0),
                0) AS score,
            COALESCE((
                SELECT jsonb_agg(to_jsonb(c) ORDER BY c.category, c.tag)
                FROM criteria c WHERE c.mode <> 'exclude' AND EXISTS (
                    SELECT 1 FROM effective_tags et WHERE et.track_id = t.id
                        AND et.category = c.category AND et.tag = c.tag
                )
            ), '[]'::jsonb) AS matched_criteria
        FROM tracks t
        WHERE t.status = 'ready' AND NOT (t.id = ANY($3::uuid[]))
            AND NOT EXISTS (
                SELECT 1 FROM criteria c WHERE c.mode = 'required' AND NOT EXISTS (
                    SELECT 1 FROM effective_tags et WHERE et.track_id = t.id
                        AND et.category = c.category AND et.tag = c.tag
                )
            )
            AND NOT EXISTS (
                SELECT 1 FROM criteria c WHERE c.mode = 'exclude' AND EXISTS (
                    SELECT 1 FROM effective_tags et WHERE et.track_id = t.id
                        AND et.category = c.category AND et.tag = c.tag
                )
            )
    ), results AS (
        SELECT *, CASE WHEN EXISTS (SELECT 1 FROM criteria WHERE mode <> 'exclude')
            THEN score ELSE 1.0 END AS final_score
        FROM ranked WHERE score > 0
            OR NOT EXISTS (SELECT 1 FROM criteria WHERE mode <> 'exclude')
    )
"""
)


async def search_tracks(pool: asyncpg.Pool, query: TagSearchRequest) -> TagSearchPage:
    args = (
        query.model_uri,
        json.dumps([item.model_dump() for item in query.criteria]),
        query.exclude_track_ids,
    )
    async with pool.acquire() as connection:
        # Словарь, число результатов и страница относятся к одному снимку БД.
        async with connection.transaction(isolation="repeatable_read", readonly=True):
            available = await get_available_tags(connection, query.model_uri)
            unknown = [
                item
                for item in query.criteria
                if item.tag not in available[item.category]
            ]
            if unknown:
                raise UnknownTagsError(unknown)
            total = await connection.fetchval(
                RANKING_CTE + "SELECT count(*) FROM results", *args
            )
            rows = await connection.fetch(
                RANKING_CTE
                + """
                SELECT id, final_score, matched_criteria FROM results
                ORDER BY final_score DESC, source, external_id, id
                LIMIT $4 OFFSET $5
                """,
                *args,
                query.limit,
                query.offset,
            )
            tracks = await get_tracks_by_ids(connection, [row["id"] for row in rows])
    return TagSearchPage(
        items=[
            TagSearchHit(
                track=tracks[row["id"]],
                score=row["final_score"],
                matched_criteria=json.loads(row["matched_criteria"]),
            )
            for row in rows
        ],
        total=total,
        limit=query.limit,
        offset=query.offset,
        model_uri=query.model_uri,
    )
