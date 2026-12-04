"""Проверка текстового ответа LLM без агента, инструментов и подключения к БД.

Запуск из корня проекта:
    uv run --no-sync python -m training.check_llm
"""

import argparse

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from music_mood_search.config import get_settings

DEFAULT_PROMPT = "Как назвать кошку? Предложи пять имён"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.exit(2, "Сообщение не должно быть пустым.\n")
    settings = get_settings()
    key = settings.llm_api_key
    if key is None or not key.get_secret_value().strip():
        parser.exit(2, "Укажите LLM_API_KEY в .env.\n")
    try:
        with OpenAI(
            base_url=settings.llm_base_url,
            api_key=key.get_secret_value(),
            timeout=30,
            max_retries=0,
        ) as client:
            response = client.chat.completions.create(
                model=settings.llm_model,
                messages=[{"role": "user", "content": args.prompt}],
                max_tokens=512,
                temperature=0.2,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
    except AuthenticationError:
        parser.exit(1, "Шлюз отклонил ключ: проверьте LLM_API_KEY.\n")
    except RateLimitError:
        parser.exit(1, "Достигнут лимит шлюза. Повторите запрос позже.\n")
    except APITimeoutError:
        parser.exit(1, "Ответ модели не получен за 30 секунд.\n")
    except APIConnectionError:
        parser.exit(1, "Не удалось подключиться к LLM-шлюзу.\n")
    except APIStatusError as exc:
        parser.exit(1, f"Шлюз вернул HTTP {exc.status_code}.\n")
    if not response.choices or not response.choices[0].message.content:
        parser.exit(1, "Шлюз вернул пустой текстовый ответ.\n")
    print(response.choices[0].message.content.strip())
    if response.choices[0].finish_reason == "length":
        print("Ответ обрезан лимитом выходных токенов.")
    if response.usage is not None:
        print(
            f"Токены: вход {response.usage.prompt_tokens}, "
            f"выход {response.usage.completion_tokens}"
        )


if __name__ == "__main__":
    main()
