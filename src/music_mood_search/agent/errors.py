import re


class AgentError(Exception):
    """Ошибка, которую API может вернуть без содержимого запроса к LLM."""

    def __init__(
        self,
        status_code: int,
        message: str,
        retry_after: int | None = None,
        *,
        diagnostics: dict | None = None,
    ):
        self.status_code = status_code
        self.message = message
        self.retry_after = retry_after
        self.diagnostics = diagnostics
        super().__init__(message)


def gateway_diagnostics(status_code: int, body: object) -> dict:
    """Оставляет HTTP-статус и короткие технические коды, без текста ответа.

    Поле message может содержать исходные данные. Его и произвольные поля
    шлюза не возвращаем даже при диагностике ошибки.
    """
    result = {"status_code": status_code}
    if not isinstance(body, dict):
        return result
    error = body.get("error", body)
    if not isinstance(error, dict):
        return result
    for name in ("type", "code", "param"):
        value = error.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            result[name] = value
        elif isinstance(value, str) and re.fullmatch(
            r"[A-Za-z0-9_.\[\]-]{1,100}", value
        ):
            result[name] = value
    return result
