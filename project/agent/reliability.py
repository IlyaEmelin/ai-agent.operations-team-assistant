"""Задача 4. Надёжность внешних вызовов (`agent/reliability.py`).

Модуль реализует обёртки для работы с нестабильными внешними сервисами
(платёжный шлюз партнёра, производственный календарь `isdayoff.ru`, сервер LLM):
- `read_with_retry(url, params, headers)` — идемпотентное чтение (`GET`) с таймаутом 5 с,
  до 3 попыток с паузами 0.5 с и 1.0 с при 429, 5xx и обрыве/таймауте (`no_response`);
- `write_with_check(url, payload, request_id, headers)` — контролируемая запись (`POST`)
  с таймаутом 5 с: без `request_id` строго 1 попытка, с `request_id` передаёт ключ
  идемпотентности в теле каждого запроса и делает до 3 попыток по тем же правилам;
- `llm_with_retry(call)` — вызов языковой модели до 3 попыток с паузами 0.5 с и 1.0 с
  при 429, 5xx и сетевых обрывах/таймаутах.

Каждая попытка HTTP-вызова фиксируется через `support.journal.log_call`, где секреты
(`api_key`, `request_id`, `token`, `password`) автоматически маскируются как `***`.
"""
from __future__ import annotations

import time
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse

import requests
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from support import journal

T = TypeVar("T")

HTTP_TIMEOUT_SECONDS: float = 5.0
MAX_ATTEMPTS: int = 3
INITIAL_DELAY_SECONDS: float = 0.5


def _extract_path(url: str) -> str:
    """Извлекает путь HTTP-запроса из полного URL для записи в журнал.

    Args:
        url: Полный URL внешнего ресурса.

    Returns:
        str: Путь URL (например, `'/payment_status'`, `'/refund'` или `'/20260810'`).
    """
    parsed = urlparse(str(url))
    return parsed.path or "/"


def _build_log_params(
    params: dict[str, Any] | None,
    headers: dict[str, str] | None,
) -> dict[str, Any]:
    """Собирает словарь параметров вызова для `journal.log_call`.

    Копирует переданные параметры запроса/тела и добавляет `api_key` из заголовка
    `X-Api-Key`, чтобы `journal.masked` замаскировал секрет как `'***'` в трассировке.

    Args:
        params: Query-параметры или тело запроса.
        headers: HTTP-заголовки запроса.

    Returns:
        dict[str, Any]: Словарь параметров для передачи в `journal.log_call`.
    """
    log_params: dict[str, Any] = dict(params or {})
    if headers:
        for header_name, header_value in headers.items():
            if header_name.lower() == "x-api-key":
                log_params["api_key"] = header_value
            elif header_name.lower() == "authorization":
                log_params["token"] = header_value
    return log_params


def _is_retryable_http_status(status_code: int) -> bool:
    """Проверяет, подлежит ли HTTP-код повторной попытке.

    Повторяются только временные отказы внешнего сервиса: `429 Too Many Requests`
    и серверные ошибки `5xx` (`500`, `502`, `503`, `504` и др.). Клиентские ошибки
    `400`, `401`, `403`, `404` не повторяются.

    Args:
        status_code: Числовой HTTP-код ответа.

    Returns:
        bool: `True`, если запрос следует повторить, иначе `False`.
    """
    return status_code == 429 or status_code >= 500


def read_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> Any:
    """Выполняет идемпотентный GET-запрос с таймаутом 5 с и повторными попытками.

    Делает до 3 попыток с паузами 0.5 с и 1.0 с между попытками. Повтор выполняется
    только при кодах `429`, `5xx` и при обрыве соединения или таймауте (`no_response`).
    Каждая попытка записывается в журнал через `journal.log_call`.

    Args:
        url: Полный URL ресурса для GET-запроса.
        params: Словарь query-параметров запроса (опционально).
        headers: Словарь HTTP-заголовков запроса (опционально).

    Returns:
        Any: Разобранный JSON-ответ (для шлюза партнёра), число `0`/`1` или строка
            (для производственного календаря `isdayoff.ru`), либо `None` после
            исчерпания попыток или при невосстановимой ошибке (`4xx`, кроме `429`).
    """
    delay = INITIAL_DELAY_SECONDS
    path = _extract_path(url)
    log_params = _build_log_params(params, headers)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            took = time.perf_counter() - started
            journal.log_call("GET", path, log_params, response.status_code, attempt, took)

            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError:
                    text = response.text.strip()
                    if text in ("0", "1"):
                        return int(text)
                    return text

            if _is_retryable_http_status(response.status_code) and attempt < MAX_ATTEMPTS:
                time.sleep(delay)
                delay *= 2
                continue
            return None

        except requests.RequestException:
            took = time.perf_counter() - started
            journal.log_call("GET", path, log_params, "no_response", attempt, took)
            if attempt < MAX_ATTEMPTS:
                time.sleep(delay)
                delay *= 2

    return None


def write_with_check(
    url: str,
    payload: dict[str, Any],
    request_id: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Выполняет POST-запрос на изменение состояния с защитой идемпотентности.

    Если `request_id` не передан (`None` или пустая строка), функция делает строго
    одну попытку (`max_attempts = 1`), так как повторять неидемпотентную операцию
    записи после `500` или таймаута небезопасно.
    Если `request_id` задан, он добавляется в JSON-тело каждого запроса, и функция
    выполняет до 3 попыток с таймаутом 5 с и паузами 0.5 с и 1.0 с при `429`, `5xx`
    и `no_response`. Каждая попытка фиксируется через `journal.log_call`.

    Args:
        url: Полный URL ресурса для POST-запроса.
        payload: Словарь с данными тела запроса (например, `{"order_id": ..., "amount": ...}`).
        request_id: Стабильный ключ идемпотентности операции (например, `'refund-4126'`).
        headers: Словарь HTTP-заголовков запроса (опционально).

    Returns:
        dict[str, Any] | None: Словарь JSON-ответа сервера при `200 OK` (включая
            ответ идемпотентного повтора `{"order_id": ..., "duplicate": True}`),
            либо `None` после исчерпания попыток или при ошибке `4xx` (кроме `429`).
    """
    delay = INITIAL_DELAY_SECONDS
    path = _extract_path(url)
    clean_request_id = str(request_id).strip() if request_id is not None else ""

    body: dict[str, Any] = dict(payload or {})
    if clean_request_id:
        body["request_id"] = clean_request_id

    log_params = _build_log_params(body, headers)
    max_attempts = MAX_ATTEMPTS if clean_request_id else 1

    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        try:
            response = requests.post(
                url,
                json=body,
                headers=headers,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            took = time.perf_counter() - started
            journal.log_call("POST", path, log_params, response.status_code, attempt, took)

            if response.status_code == 200:
                try:
                    data = response.json()
                    return data if isinstance(data, dict) else {"result": data}
                except ValueError:
                    return None

            if _is_retryable_http_status(response.status_code) and attempt < max_attempts:
                time.sleep(delay)
                delay *= 2
                continue
            return None

        except requests.RequestException:
            took = time.perf_counter() - started
            journal.log_call("POST", path, log_params, "no_response", attempt, took)
            if attempt < max_attempts:
                time.sleep(delay)
                delay *= 2

    return None


def _is_retryable_llm_exception(exc: Exception) -> bool:
    """Определяет, является ли исключение при вызове LLM временным и повторимым.

    Повторяются ошибки превышения лимита (`429`), серверные сбои (`5xx`),
    таймауты и обрывы соединения.

    Args:
        exc: Перехваченное исключение при обращении к модели.

    Returns:
        bool: `True`, если вызов модели можно безопасно повторить, иначе `False`.
    """
    if isinstance(
        exc,
        (
            RateLimitError,
            InternalServerError,
            APITimeoutError,
            APIConnectionError,
            requests.RequestException,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return True

    if isinstance(exc, APIStatusError):
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and _is_retryable_http_status(status_code):
            return True
        return False

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return _is_retryable_http_status(status_code)

    return False


def llm_with_retry(call: Callable[[], T]) -> T:
    """Выполняет вызов языковой модели с повторными попытками при временных сбоях.

    Делает до 3 попыток с паузами 0.5 с и 1.0 с при ошибках `429`, `5xx`,
    таймауте или обрыве соединения с сервером модели.

    Args:
        call: Функция без аргументов, выполняющая обращение к модели
            (например, `lambda: llm.chat(messages, TOOL_SCHEMAS)`).

    Returns:
        T: Результат, возвращённый функцией `call()`.

    Raises:
        Exception: Последнее исключение, если ошибка не подлежит повтору
            или все 3 попытки завершились неудачей.
    """
    delay = INITIAL_DELAY_SECONDS
    last_exc: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if not _is_retryable_llm_exception(exc) or attempt >= MAX_ATTEMPTS:
                raise
            time.sleep(delay)
            delay *= 2

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Не удалось выполнить вызов LLM после повторных попыток.")

