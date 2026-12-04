"""Проверка tool calling учебного шлюза без БД и PydanticAI.

Запуск из корня проекта:
    uv run --no-sync python -m training.check_llm_tools
"""

import argparse
import json

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from music_mood_search.config import get_settings

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_cat_names",
            "description": "Получить пять вариантов имени для кошки.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool-choice", choices=("auto", "required"), default="auto")
    args = parser.parse_args()
    settings = get_settings()
    key = settings.llm_api_key
    if key is None or not key.get_secret_value().strip():
        parser.exit(2, "Укажите LLM_API_KEY в .env.\n")
    messages = [
        {
            "role": "user",
            "content": (
                "Предложи пять имён для кошки. Обязательно сначала вызови "
                "инструмент get_cat_names и используй его результат."
            ),
        }
    ]
    stage = "получение вызова инструмента"
    try:
        with OpenAI(
            base_url=settings.llm_base_url,
            api_key=key.get_secret_value(),
            timeout=30,
            max_retries=0,
        ) as client:
            common = {
                "model": settings.llm_model,
                "max_tokens": 512,
                "temperature": 0.2,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            response = client.chat.completions.create(
                **common,
                messages=messages,
                tools=TOOLS,
                tool_choice=args.tool_choice,
            )
            if not response.choices:
                parser.exit(1, "Шлюз вернул пустой список ответов.\n")
            message = response.choices[0].message
            if not message.tool_calls:
                print(message.content or "Пустой ответ")
                parser.exit(1, "Модель ответила без вызова инструмента.\n")
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                if call.type != "function" or call.function.name != "get_cat_names":
                    parser.exit(1, "Модель запросила неизвестный инструмент.\n")
                try:
                    arguments = json.loads(call.function.arguments)
                except (ValueError, TypeError):
                    parser.exit(1, "Аргументы инструмента не являются JSON.\n")
                if arguments != {}:
                    parser.exit(1, "Инструмент не принимает аргументов.\n")
                print("Получен вызов get_cat_names, возвращаю тестовые имена.")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            ["Луна", "Муся", "Нюша", "Соня", "Буся"],
                            ensure_ascii=False,
                        ),
                    }
                )
            stage = "ответ после результата инструмента"
            response = client.chat.completions.create(**common, messages=messages)
    except APITimeoutError:
        parser.exit(1, f"Этап: {stage}. Ответ не получен за 30 секунд.\n")
    except APIConnectionError:
        parser.exit(1, f"Этап: {stage}. Не удалось подключиться к шлюзу.\n")
    except APIStatusError as exc:
        # Здесь только фиксированный тестовый запрос без данных каталога.
        body = exc.body
        error = body.get("error", body) if isinstance(body, dict) else body
        detail = error.get("message", "") if isinstance(error, dict) else str(error)
        detail = str(detail).replace(key.get_secret_value(), "[скрыто]")[:2000]
        parser.exit(1, f"Этап: {stage}. HTTP {exc.status_code}.\n{detail}\n")
    if not response.choices or not response.choices[0].message.content:
        parser.exit(1, "После инструмента модель вернула пустой текст.\n")
    print(response.choices[0].message.content.strip())
    print("Проверка tool calling завершена успешно.")


if __name__ == "__main__":
    main()
