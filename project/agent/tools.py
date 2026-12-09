"""Задача 1. Инструменты для работы с внешними сервисами и реестр агента.

Модуль реализует функции инструментов по контракту `support/schemas.py`
и предоставляет единый реестр `TOOL_FUNCTIONS`:
- `search_regulations(query)` — поиск по регламентам из `support.data`;
- `get_order(order_id)` — карточка заказа из `support.data`;
- `get_payment_status(order_id)` — `GET /payment_status` через `read_with_retry`;
- `business_days_after(start_date, days)` — расчёт даты через `isdayoff.ru` с fallback по Р-18;
- `create_refund(order_id, amount)` — `POST /refund` через `write_with_check` (`request_id="refund-<order_id>"`);
- `finish(answer)` — завершение работы агента с итоговым ответом.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from typing import Any, Callable

from dotenv import load_dotenv

from agent.reliability import read_with_retry, write_with_check
from support.data import MONTHS, STATUS_RU, get_order, search_regulations

load_dotenv()

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://127.0.0.1:8010").rstrip("/")
CALENDAR_URL = os.getenv("CALENDAR_URL", "https://isdayoff.ru").rstrip("/")
API_KEY = os.getenv("PARTNER_API_KEY", "demo-key")


def _gateway_headers() -> dict[str, str]:
    """Формирует заголовки авторизации для платёжного шлюза партнёра.

    Returns:
        dict[str, str]: Словарь HTTP-заголовков с ключом `X-Api-Key`.
    """
    return {"X-Api-Key": API_KEY}


def _format_date_ru(target: date) -> str:
    """Форматирует дату в русское текстовое представление.

    Args:
        target: Объект даты для форматирования.

    Returns:
        str: Строка вида `'14 августа 2026'`.
    """
    return f"{target.day} {MONTHS[target.month - 1]} {target.year}"


def _parse_isdayoff_flag(raw: Any) -> int | None:
    """Преобразует ответ сервиса `isdayoff.ru` к признаку рабочего или выходного дня.

    Args:
        raw: Сырой ответ, полученный от обёртки чтения (`int`, `str` или `dict`).

    Returns:
        int | None: `0` для рабочего дня, `1` для выходного/праздничного дня,
            либо `None`, если ответ некорректен или сервис недоступен.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int) and raw in (0, 1):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped in ("0", "1"):
            return int(stripped)
    if isinstance(raw, dict):
        val = raw.get("value", raw.get("result"))
        if val in (0, 1, "0", "1"):
            return int(val)
    return None


def get_payment_status(order_id: str) -> dict[str, Any]:
    """Получает статус платежа по заказу у платёжного партнёра (`GET /payment_status`).

    Запрос выполняется через `read_with_retry` с заголовком `X-Api-Key` из
    переменной окружения `PARTNER_API_KEY`.

    Args:
        order_id: Номер заказа в строковом виде (например, `'4104'`).

    Returns:
        dict[str, Any]: Словарь со статусом платежа от шлюза (дополненный `status_ru`)
            либо словарь с ключом `error`, если шлюз недоступен после всех попыток.
    """
    clean_order_id = str(order_id).strip()
    result = read_with_retry(
        f"{GATEWAY_URL}/payment_status",
        params={"order_id": clean_order_id},
        headers=_gateway_headers(),
    )
    if not isinstance(result, dict):
        return {
            "order_id": clean_order_id,
            "error": (
                "платёжный шлюз партнёра временно недоступен после повторных попыток; "
                "передайте обращение оператору"
            ),
        }
    response = dict(result)
    status_code = response.get("status")
    if isinstance(status_code, str) and status_code in STATUS_RU:
        response.setdefault("status_ru", STATUS_RU[status_code])
    return response


def business_days_after(start_date: str, days: int) -> dict[str, Any]:
    """Рассчитывает дату через `days` рабочих дней после `start_date`.

    Перебирает календарные дни строго после `start_date`, пропуская субботу и
    воскресенье, и проверяет каждый будний день через `https://isdayoff.ru/ГГГГММДД`
    с помощью `read_with_retry`. Если календарь недоступен, рассчитывает срок по
    пятидневной рабочей неделе с пометкой `«праздники не учтены»` (регламент Р-18).

    Args:
        start_date: Начальная дата в формате `ГГГГ-ММ-ДД` (сама дата в расчёт не входит).
        days: Количество рабочих дней (`1..30`).

    Returns:
        dict[str, Any]: Словарь с датой в формате ISO (`date`, `date_iso`), текстовом
            виде (`date_ru`, `date_short_ru`, `date_dots`) и опциональной пометкой
            `note="праздники не учтены"`, либо словарь с полем `error`.
    """
    try:
        current = datetime.strptime(str(start_date).strip(), "%Y-%m-%d").date()
    except ValueError:
        return {"error": f"некорректный формат даты '{start_date}', ожидается ГГГГ-ММ-ДД"}

    try:
        remaining = int(days)
    except (TypeError, ValueError):
        return {"error": f"некорректное число рабочих дней '{days}'"}

    if remaining < 1 or remaining > 30:
        return {"error": "число рабочих дней должно быть в диапазоне от 1 до 30"}

    calendar_available = True
    fallback_used = False

    while remaining > 0:
        current += timedelta(days=1)
        if current.weekday() >= 5:
            continue

        if calendar_available:
            ymd = current.strftime("%Y%m%d")
            raw = read_with_retry(f"{CALENDAR_URL}/{ymd}", params=None, headers=None)
            day_flag = _parse_isdayoff_flag(raw)
            if day_flag is None:
                calendar_available = False
                fallback_used = True
                remaining -= 1
            elif day_flag == 0:
                remaining -= 1
            else:
                continue
        else:
            remaining -= 1

    iso_date = current.isoformat()
    date_ru = _format_date_ru(current)
    date_short_ru = f"{current.day} {MONTHS[current.month - 1]}"
    date_dots = current.strftime("%d.%m.%Y")

    result: dict[str, Any] = {
        "start_date": str(start_date).strip(),
        "days": int(days),
        "date": iso_date,
        "date_iso": iso_date,
        "date_ru": date_ru,
        "date_short_ru": date_short_ru,
        "date_dots": date_dots,
    }
    if fallback_used:
        result["note"] = "праздники не учтены"
    return result


def create_refund(order_id: str, amount: int) -> dict[str, Any]:
    """Оформляет возврат денег клиенту в шлюзе партнёра (`POST /refund`).

    Выполняет запрос через `write_with_check` со стабильным ключом идемпотентности
    `request_id = f"refund-{order_id}"`, что предотвращает создание повторного
    возврата при сетевых сбоях и таймаутах.

    Args:
        order_id: Номер отменённого заказа.
        amount: Сумма возврата в рублях (равна сумме заказа).

    Returns:
        dict[str, Any]: Ответ шлюза о создании возврата (включая обработку
            идемпотентного повтора `duplicate=True`) либо словарь с ключом `error`.
    """
    clean_order_id = str(order_id).strip()
    int_amount = int(amount)
    request_id = f"refund-{clean_order_id}"

    result = write_with_check(
        f"{GATEWAY_URL}/refund",
        payload={"order_id": clean_order_id, "amount": int_amount},
        request_id=request_id,
        headers=_gateway_headers(),
    )
    if not isinstance(result, dict):
        return {
            "order_id": clean_order_id,
            "amount": int_amount,
            "error": (
                "не удалось подтвердить создание возврата в шлюзе партнёра после повторных попыток; "
                "передайте обращение оператору"
            ),
        }

    response = dict(result)
    response.setdefault("order_id", clean_order_id)
    response.setdefault("amount", int_amount)
    if response.get("duplicate"):
        response.setdefault("refund", "created")
    response.setdefault("credit_timeframe", "3 рабочих дня (регламент Р-05)")
    return response


def finish(answer: str) -> dict[str, Any]:
    """Завершает работу агента и возвращает итоговый ответ сотруднику.

    Args:
        answer: Итоговый текст ответа на русском языке по результатам инструментов.

    Returns:
        dict[str, Any]: Словарь с полями `answer` и `finished=True`.
    """
    return {"answer": str(answer).strip(), "finished": True}


TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "search_regulations": search_regulations,
    "get_order": get_order,
    "get_payment_status": get_payment_status,
    "business_days_after": business_days_after,
    "create_refund": create_refund,
    "finish": finish,
}
