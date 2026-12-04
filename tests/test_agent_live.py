"""Отдельная платная проверка учебного шлюза, выключенная по умолчанию."""

import os

import pytest

from music_mood_search.agent.schemas import ChatRequest
from music_mood_search.agent.service import AgentService
from music_mood_search.config import Settings
from tests.test_agent_integration import agent_catalog as agent_catalog

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_AGENT_LIVE_TEST") != "1",
    reason="Set RUN_AGENT_LIVE_TEST=1 to call the real educational LLM gateway",
)


async def test_real_gateway_tool_calling(agent_catalog):
    pool, _ = agent_catalog
    settings = Settings()
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value():
        pytest.skip("LLM_API_KEY is not configured")
    service = AgentService(settings)
    try:
        response = await service.chat(
            pool,
            ChatRequest(
                message=(
                    "Получите словарь тегов инструментом, затем найдите один спокойный "
                    "электронный трек через поиск. Ничего не сохраняйте."
                )
            ),
        )
    finally:
        await service.aclose()
    assert response.answer
    assert len(response.selection) == 1
    assert response.created_playlist is None
    names = [event.name for event in response.tools]
    assert "get_available_tags" in names
    assert "search_by_tags" in names
