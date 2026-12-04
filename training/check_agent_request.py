"""Диагностика первого запроса агента без БД и выполнения инструментов.

Отправляет не более трёх запросов к шлюзу, последовательно.
Использует фиксированное сообщение и пустую подборку.
"""

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from openai import APIConnectionError, APIStatusError, APITimeoutError

from music_mood_search.agent.context import AgentDeps
from music_mood_search.agent.service import AgentService
from music_mood_search.config import Settings


class RequestCaptured(Exception):
    """Останавливает агент до отправки запроса и выполнения инструментов."""


async def probe() -> None:
    settings = Settings()
    key = settings.llm_api_key
    if key is None or not key.get_secret_value().strip():
        print("Укажите LLM_API_KEY в .env.")
        return
    service = AgentService(settings)
    captured = {}

    async def capture(**kwargs):
        captured.update(kwargs)
        raise RequestCaptured

    try:
        deps = AgentDeps(
            db=None,
            session_id=uuid4(),
            selected_ids=[],
            known_tracks={},
            allow_playlist_write=False,
            model_uri=None,
            limiter=service.limiter,
            max_context_bytes=settings.agent_context_bytes,
        )
        create = service.client.chat.completions.create
        with patch.object(
            service.client.chat.completions,
            "create",
            AsyncMock(side_effect=capture),
        ):
            try:
                await service.agent.run(
                    "Получи словарь тегов инструментом get_available_tags.",
                    deps=deps,
                )
            except RequestCaptured:
                pass
        if not captured:
            raise RuntimeError("Не удалось перехватить запрос агента")
        tools = captured.get("tools", [])
        print("Инструменты:", [t["function"]["name"] for t in tools])
        print("Исходный tool_choice:", captured.get("tool_choice"))
        print(
            "Строгие схемы:",
            [t["function"]["name"] for t in tools if t["function"].get("strict")],
        )
        for variant in ("original", "auto", "auto_without_strict"):
            parameters = dict(captured)
            if variant != "original":
                parameters["tool_choice"] = "auto"
            if variant == "auto_without_strict":
                parameters["tools"] = deepcopy(tools)
                for tool in parameters["tools"]:
                    tool["function"].pop("strict", None)
            print(f"\nРежим: {variant}")
            try:
                response = await create(**parameters)
            except APIStatusError as exc:
                body = exc.body
                error = body.get("error", body) if isinstance(body, dict) else body
                detail = (
                    error.get("message", "") if isinstance(error, dict) else str(error)
                )
                detail = str(detail).replace(key.get_secret_value(), "[скрыто]")
                print(f"HTTP {exc.status_code}: {detail[:3000]}")
                if exc.status_code not in (400, 500):
                    break
            except APITimeoutError:
                print("Истекло время ожидания шлюза.")
                break
            except APIConnectionError:
                print("Не удалось подключиться к шлюзу.")
                break
            else:
                print("Шлюз принял запрос.")
                if response.choices:
                    choice = response.choices[0]
                    print("Причина завершения:", choice.finish_reason)
                    print(
                        "Запрошенные инструменты:",
                        [
                            call.function.name
                            for call in choice.message.tool_calls or []
                            if call.type == "function"
                        ],
                    )
                print("Инструменты не выполнялись. Диагностика завершена.")
                break
    finally:
        await service.aclose()


if __name__ == "__main__":
    asyncio.run(probe())
