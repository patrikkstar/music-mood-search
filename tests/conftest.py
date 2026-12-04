import os
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from music_mood_search.app import app


@pytest_asyncio.fixture
async def client() -> AsyncClient:
    transport = ASGITransport(app=app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as test_client:
        yield test_client


@pytest_asyncio.fixture
async def catalog_pool():
    """Создаёт временную схему каталога, не меняя данные приложения."""
    dsn = os.getenv("CATALOG_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set CATALOG_TEST_DATABASE_URL to test against PostgreSQL")
    schema = f"catalog_test_{uuid4().hex}"
    connection = await asyncpg.connect(dsn)
    await connection.execute(f'CREATE SCHEMA "{schema}"')
    pool = None
    try:
        pool = await asyncpg.create_pool(
            dsn,
            min_size=1,
            max_size=3,
            server_settings={"search_path": schema},
        )
        for name in (
            "002_catalog.sql",
            "003_audio_embeddings.sql",
            "004_playlists.sql",
            "005_agent_sessions.sql",
        ):
            migration = (Path("migrations") / name).read_text(encoding="utf-8")
            await pool.execute(migration)
            await pool.execute(migration)  # Проверяем повторное применение.
        yield pool
    finally:
        if pool is not None:
            await pool.close()
        await connection.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await connection.close()
