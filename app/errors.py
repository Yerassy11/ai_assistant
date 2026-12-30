import httpx
import httpx2
from google.genai.errors import APIError
from langchain_core.exceptions import ModelError, ModelRateLimitError
from sqlalchemy.exc import SQLAlchemyError

REQUEST_ERRORS = (
    SQLAlchemyError,
    APIError,
    ModelError,
    httpx.RequestError,
    httpx2.RequestError,
    ValueError,
)


def error_info(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, SQLAlchemyError):
        return 503, "Ошибка подключения или запроса к PostgreSQL."
    if isinstance(exc, ModelRateLimitError) or getattr(exc, "code", None) == 429:
        return 429, "Достигнут лимит Gemini. Повтори запрос позже."
    if isinstance(exc, (httpx.TimeoutException, httpx2.TimeoutException)):
        return 504, "Истекло время ожидания Gemini."
    return (
        502,
        "Не удалось получить ответ Gemini. Проверь сеть, ключ и настройки модели.",
    )
