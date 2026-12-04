from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request

from music_mood_search.api.dependencies import get_db_pool
from music_mood_search.catalog_schemas import (
    MODEL_URI_PATTERN,
    CatalogPage,
    CatalogTrack,
    TagSearchPage,
    TagSearchRequest,
)
from music_mood_search.services import catalog
from music_mood_search.services.search import UnknownTagsError, search_tracks

router = APIRouter(prefix="/api/v1", tags=["catalog"])


@router.get("/tracks", response_model=CatalogPage)
async def list_tracks(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> CatalogPage:
    return await catalog.list_tracks(get_db_pool(request), limit=limit, offset=offset)


@router.get("/tags", response_model=dict[str, list[str]])
async def available_tags(
    request: Request,
    model_uri: str | None = Query(default=None, pattern=MODEL_URI_PATTERN),
) -> dict[str, list[str]]:
    return await catalog.get_available_tags(get_db_pool(request), model_uri)


@router.post("/tracks/search", response_model=TagSearchPage)
async def search(payload: TagSearchRequest, request: Request) -> TagSearchPage:
    try:
        return await search_tracks(get_db_pool(request), payload)
    except UnknownTagsError as exc:
        raise HTTPException(
            422,
            detail={
                "message": str(exc),
                "unknown_tags": [
                    {"category": item.category, "tag": item.tag}
                    for item in exc.criteria
                ],
            },
        ) from None


@router.get("/tracks/{track_id}", response_model=CatalogTrack)
async def get_track(track_id: UUID, request: Request) -> CatalogTrack:
    track = await catalog.get_track(get_db_pool(request), track_id)
    if track is None:
        raise HTTPException(404, "Track not found")
    return track
