from uuid import UUID

import asyncpg
from fastapi import APIRouter, HTTPException, Query, Request

from music_mood_search.api.dependencies import get_db_pool
from music_mood_search.playlist_schemas import (
    PlaylistCreate,
    PlaylistDetail,
    PlaylistPage,
)
from music_mood_search.services import playlists

router = APIRouter(prefix="/api/v1/playlists", tags=["playlists"])


@router.post("", response_model=PlaylistDetail, status_code=201)
async def create_playlist(payload: PlaylistCreate, request: Request) -> PlaylistDetail:
    try:
        return await playlists.create_playlist(get_db_pool(request), payload)
    except playlists.InvalidPlaylistTracksError as exc:
        raise HTTPException(
            422,
            detail={
                "message": str(exc),
                "missing_track_ids": [str(track_id) for track_id in exc.missing],
                "not_ready_track_ids": [str(track_id) for track_id in exc.not_ready],
            },
        ) from None
    except asyncpg.ForeignKeyViolationError:
        raise HTTPException(409, "Catalog changed; repeat the request") from None


@router.get("", response_model=PlaylistPage)
async def list_playlists(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> PlaylistPage:
    return await playlists.list_playlists(
        get_db_pool(request), limit=limit, offset=offset
    )


@router.get("/{playlist_id}", response_model=PlaylistDetail)
async def get_playlist(playlist_id: UUID, request: Request) -> PlaylistDetail:
    result = await playlists.get_playlist(get_db_pool(request), playlist_id)
    if result is None:
        raise HTTPException(404, "Playlist not found")
    return result
