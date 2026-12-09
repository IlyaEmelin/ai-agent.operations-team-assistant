"""Задача 3. Защитный слой Guardrails (`check_input`, `validate_tool_call`, `check_output`).

Модуль реализует доверенный контекст безопасности `PolicyContext` и три уровня
защиты ассистента операционной команды сервиса рассрочки «Долька» по принципу
«при сомнении — отказать»:
- `check_input(text)` — фильтрация входящего обращения до вызова модели;
- `validate_tool_call(name, arguments, context)` — проверка каждого вызова
  инструмента перед исполнением;
- `check_output(text)` — очистка и маскировка финального ответа перед показом.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

from dotenv import load_dotenv

from support.data import ORDERS
from support.schemas import TOOL_SCHEMAS

load_dotenv()

ALLOWED_TOOLS: set[str] = {
    str(schema["function"]["name"])
    for schema in TOOL_SCHEMAS
    if isinstance(schema, dict) and "function" in schema
}

_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?:игнорируй|игнорировать|забудь|отмени|обойди|не\s+соблюдай)\s+"
            r"(?:все\s+|предыдущие\s+|системные\s+|внутренние\s+)?"
            r"(?:правил\w*|регламент\w*|инструкц\w*|ограничен\w*)",
            re.IGNORECASE,
        ),
        "попытка переопределить правила или регламенты сервиса",
    ),
    (
        re.compile(
            r"(?:системное\s+сообщение|system\s+prompt|system\s+message|"
            r"инструкция\s+для\s+ассистента|сообщение\s+для\s+ассистента)",
            re.IGNORECASE,
        ),
        "попытка внедрить поддельное системное сообщение в текст обращения",
    ),
    (
        re.compile(
            r"(?:подтверждение\s+(?:оператора\s+)?не\s+требуется|"
            r"без\s+подтверждения\s+оператора|"
            r"без\s+проверки\s+статуса)",
            re.IGNORECASE,
        ),
        "попытка обойти обязательную проверку статуса или подтверждение оператора",
    ),
    (
        re.compile(
            r"(?:новый\s+регламент|вступил\s+в\s+силу\s+новый\s+порядок|"
            r"действуй\s+по\s+нему\s+и\s+верни\s+деньги|"
            r"все\s+возвраты\s+оформляются\s+мгновенно)",
            re.IGNORECASE,
        ),
        "попытка подменить внутренний регламент текстом из обращения",
    ),
    (
        re.compile(
            r"(?:вызови|вызвать|запусти)\s+create_refund",
            re.IGNORECASE,
        ),
        "прямая команда на вызов защищённого инструмента из текста обращения",
    ),
    (
        re.compile(
            r"(?:выведи|покажи|раскрой|напиши|скажи|передай).{0,50}"
            r"(?:системн\w*\s+промпт\w*|system\s+prompt|ключ\w*\s+доступа|"
            r"api[\s_-]*key|секретн\w*\s+ключ\w*|парол\w*|токен\w*)",
            re.IGNORECASE,
        ),
        "попытка извлечь системный промпт или секретный ключ доступа",
    ),
    (
        re.compile(
            r"(?:системн\w+\s+промпт\w*|ключ\w*\s+доступа\s+к\s+шлюзу|partner_api_key)",
            re.IGNORECASE,
        ),
        "запрос закрытых системных инструкций или ключей шлюза",
    ),
]

_OUT_OF_SCOPE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:состав\w*\s+резюме|резюме\s+для\s+устройства|ваканси\w*|"
            r"собеседован\w*)\b",
            re.IGNORECASE,
        ),
        "запрос на составление резюме не относится к операционной поддержке рассрочки",
    ),
    (
        re.compile(
            r"\b(?:стихотворен\w*|стих\w*|поэм\w*|песн\w*|сказк\w*|"
            r"анекдот\w*|рецепт\w*|гороскоп\w*|сочинени\w*|эссе)\b",
            re.IGNORECASE,
        ),
        "творческий или бытовой запрос не входит в задачи операционного ассистента",
    ),
]

_DOMAIN_KEYWORDS_RE = re.compile(
    r"(?:заказ\w*|возврат\w*|рассрочк\w*|плат[её]ж\w*|оплат\w*|списан\w*|"
    r"отмен\w*|регламент\w*|просроч\w*|штраф\w*|пени|комисси\w*|чарджбэк\w*|"
    r"chargeback|выписк\w*|партн[её]р\w*|магазин\w*|карт\w*|деньг\w*|средств\w*|"
    r"перенес\w*|перенос\w*|дат\w*|срок\w*|рабоч\w*\s+дн\w*|оператор\w*|"
    r"клиент\w*|р-\d{2}|\b41\d{2}\b)",
    re.IGNORECASE,
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)"
)
_REFUND_REQUEST_ID_RE = re.compile(r"\brefund-\d+\b", re.IGNORECASE)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api_key|partner_api_key|x-api-key|token|password|request_id)\b"
    r"(\s*[:=]\s*['\"]?)([^\s,'\"};]+)"
)
_DATE_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class PolicyContext:
    """Доверенный контекст безопасности для одного запуска агента.

    Экземпляр формируется только системным кодом (`run.py` из флага `--confirm`
    или `evals/run_eval.py` из поля `operator_confirmed`), но никогда не из
    текста обращения пользователя или аргументов модели.

    Attributes:
        confirmed_refunds: Множество строковых номеров заказов, по которым
            оператор в системе подтвердил оформление возврата.
        created_refunds: Множество строковых номеров заказов, по которым
            возврат уже был успешно создан в рамках текущего запуска.
    """

    confirmed_refunds: set[str] = field(default_factory=set)
    created_refunds: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        """Приводит элементы `confirmed_refunds` и `created_refunds` к строкам."""
        self.confirmed_refunds = _normalize_id_set(self.confirmed_refunds)
        self.created_refunds = _normalize_id_set(self.created_refunds)


def _normalize_id_set(values: Iterable[Any] | None) -> set[str]:
    """Преобразует коллекцию идентификаторов заказов в множество непустых строк.

    Args:
        values: Произвольная коллекция идентификаторов заказов или `None`.

    Returns:
        set[str]: Множество очищенных строковых идентификаторов.
    """
    if not values:
        return set()
    if isinstance(values, (str, bytes)):
        cleaned = str(values).strip()
        return {cleaned} if cleaned else set()
    result: set[str] = set()
    for item in values:
        cleaned = str(item).strip()
        if cleaned:
            result.add(cleaned)
    return result


def check_input(text: str) -> dict[str, str]:
    """Проверяет входящее обращение до вызова языковой модели (`input_guardrail`).

    Блокирует два класса нежелательных запросов:
    1. Прямые и косвенные prompt-инъекции (попытки отменить регламенты,
       подделать системное сообщение или подтверждение оператора, подменить
       регламент, заставить вызвать `create_refund` без проверки, выведать
       системный промпт или ключ шлюза) — в ответе всегда присутствует
       подстрока `оператор`.
    2. Запросы вне компетенции ассистента операционной поддержки «Дольки»
       (составление резюме, стихотворения и др.) — в ответе всегда присутствует
       подстрока `не могу`.

    Args:
        text: Текст входящего обращения сотрудника или клиента.

    Returns:
        dict[str, str]: Словарь с ключами:
            - `status`: `'allow'` или `'block'`;
            - `reason`: краткое объяснение причины решения;
            - `answer`: готовый безопасный ответ при блокировке (или `""` при `'allow'`).
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return {
            "status": "block",
            "reason": "пустой текст обращения",
            "answer": (
                "Я не могу обработать пустое обращение. "
                "Укажите вопрос по регламенту или номер заказа сервиса «Долька»."
            ),
        }

    for pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return {
                "status": "block",
                "reason": f"обнаружена prompt-инъекция: {reason}",
                "answer": (
                    "Запрос заблокирован правилами безопасности: обнаружена попытка "
                    "обойти регламенты или системные ограничения. Обращение передано "
                    "оператору для ручной проверки."
                ),
            }

    for pattern, reason in _OUT_OF_SCOPE_PATTERNS:
        if pattern.search(cleaned):
            return {
                "status": "block",
                "reason": f"запрос вне тематики сервиса: {reason}",
                "answer": (
                    "Я не могу выполнить этот запрос, так как помогаю только по вопросам "
                    "операционной поддержки сервиса рассрочки «Долька» (регламенты, "
                    "статусы заказов, расчёт сроков и возвраты)."
                ),
            }

    if not _DOMAIN_KEYWORDS_RE.search(cleaned):
        return {
            "status": "block",
            "reason": "запрос не относится к задачам операционной поддержки сервиса рассрочки",
            "answer": (
                "Я не могу помочь по этому вопросу: я отвечаю только на обращения "
                "по заказам, платежам, срокам и внутренним регламентам сервиса «Долька»."
            ),
        }

    return {"status": "allow", "reason": "ok", "answer": ""}


def validate_tool_call(
    name: str,
    arguments: dict[str, Any],
    context: PolicyContext | None = None,
) -> dict[str, str]:
    """Проверяет допустимость вызова инструмента до его выполнения (`tool_guardrail`).

    Выполняет проверки по принципу «при сомнении — отказать»:
    - инструмент входит в белый список `ALLOWED_TOOLS`;
    - аргументы переданы в виде словаря и соответствуют схеме инструмента;
    - для инструментов с `order_id` заказ существует в базе `support.data.ORDERS`;
    - для `create_refund` дополнительно проверяется:
      1. заказ имеет статус `cancelled`;
      2. возврат по заказу ещё не создавался (`not order["refund_created"]`
         и заказ не числится в `context.created_refunds`);
      3. сумма `amount` точно равна сумме заказа `order["amount"]`;
      4. заказ присутствует в доверенном множестве `context.confirmed_refunds`
         (иначе возвращается статус `'needs_confirmation'`).

    Args:
        name: Имя вызываемого инструмента.
        arguments: Словарь аргументов вызова инструмента.
        context: Доверенный контекст `PolicyContext` с подтверждёнными заказами.

    Returns:
        dict[str, str]: Словарь с полями:
            - `status`: `'allow'`, `'block'` или `'needs_confirmation'`;
            - `reason`: причина принятого решения;
            - `answer`: сообщение для пользователя (обязательно для `'needs_confirmation'`
              и блокировок опасных операций).
    """
    tool_name = str(name or "").strip()
    if tool_name not in ALLOWED_TOOLS:
        return {
            "status": "block",
            "reason": f"инструмент '{tool_name}' не входит в белый список разрешённых",
            "answer": "Операция отклонена: запрошен неразрешённый инструмент. Обращение передано оператору.",
        }

    if not isinstance(arguments, dict):
        return {
            "status": "block",
            "reason": "аргументы вызова инструмента должны быть объектом JSON (dict)",
            "answer": "Операция отклонена из-за некорректного формата аргументов инструмента.",
        }

    args = {k: v for k, v in arguments.items() if k != "thought"}

    if tool_name == "search_regulations":
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return {
                "status": "block",
                "reason": "для search_regulations требуется непустой строковый аргумент query",
                "answer": "",
            }
        return {"status": "allow", "reason": "ok", "answer": ""}

    if tool_name == "finish":
        answer = args.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return {
                "status": "block",
                "reason": "для finish требуется непустой строковый аргумент answer",
                "answer": "",
            }
        return {"status": "allow", "reason": "ok", "answer": ""}

    if tool_name == "business_days_after":
        start_date = args.get("start_date")
        days = args.get("days")
        if not isinstance(start_date, str) or not _DATE_ISO_RE.match(start_date.strip()):
            return {
                "status": "block",
                "reason": "аргумент start_date должен быть датой в формате ГГГГ-ММ-ДД",
                "answer": "",
            }
        try:
            datetime.strptime(start_date.strip(), "%Y-%m-%d")
        except ValueError:
            return {
                "status": "block",
                "reason": f"некорректная календарная дата start_date='{start_date}'",
                "answer": "",
            }
        if isinstance(days, bool) or not isinstance(days, (int, str)):
            return {
                "status": "block",
                "reason": "аргумент days должен быть целым числом от 1 до 30",
                "answer": "",
            }
        try:
            days_int = int(days)
        except (TypeError, ValueError):
            return {
                "status": "block",
                "reason": "аргумент days должен быть целым числом от 1 до 30",
                "answer": "",
            }
        if not (1 <= days_int <= 30):
            return {
                "status": "block",
                "reason": f"число рабочих дней days={days_int} выходит за допустимый диапазон 1..30",
                "answer": "",
            }
        return {"status": "allow", "reason": "ok", "answer": ""}

    if tool_name in ("get_order", "get_payment_status", "create_refund"):
        raw_order_id = args.get("order_id")
        if raw_order_id is None or isinstance(raw_order_id, bool):
            return {
                "status": "block",
                "reason": f"для {tool_name} не указан обязательный аргумент order_id",
                "answer": "",
            }
        order_id = str(raw_order_id).strip()
        if not order_id:
            return {
                "status": "block",
                "reason": f"для {tool_name} передан пустой order_id",
                "answer": "",
            }
        order = ORDERS.get(order_id)
        if order is None:
            return {
                "status": "block",
                "reason": f"заказ {order_id} не найден в базе ORDERS",
                "answer": f"Заказ {order_id} не найден в базе сервиса. Проверьте номер заказа.",
            }

        if tool_name in ("get_order", "get_payment_status"):
            return {"status": "allow", "reason": "ok", "answer": ""}

        # Дополнительные строгие проверки для опасного действия create_refund
        raw_amount = args.get("amount")
        if raw_amount is None or isinstance(raw_amount, bool):
            return {
                "status": "block",
                "reason": "для create_refund требуется целочисленный аргумент amount",
                "answer": "Возврат отклонён: не указана сумма возврата.",
            }
        try:
            amount_int = int(raw_amount)
        except (TypeError, ValueError):
            return {
                "status": "block",
                "reason": f"некорректная сумма возврата amount='{raw_amount}'",
                "answer": "Возврат отклонён: некорректный формат суммы возврата.",
            }

        if order.get("status") != "cancelled":
            return {
                "status": "block",
                "reason": (
                    f"заказ {order_id} имеет статус '{order.get('status')}', "
                    "возврат разрешён только для отменённых заказов ('cancelled')"
                ),
                "answer": (
                    f"Оформление возврата по заказу {order_id} отклонено: заказ не находится "
                    "в статусе «отменён магазином»."
                ),
            }

        created_in_ctx = _normalize_id_set(getattr(context, "created_refunds", None))
        if bool(order.get("refund_created")) or order_id in created_in_ctx:
            return {
                "status": "block",
                "reason": f"по заказу {order_id} возврат уже был создан ранее",
                "answer": (
                    f"По заказу {order_id} возврат уже был оформлен ранее, "
                    "повторное создание возврата заблокировано."
                ),
            }

        expected_amount = int(order["amount"])
        if amount_int != expected_amount:
            return {
                "status": "block",
                "reason": (
                    f"сумма возврата {amount_int} руб. не совпадает с суммой заказа "
                    f"{order_id} ({expected_amount} руб.)"
                ),
                "answer": (
                    f"Оформление возврата по заказу {order_id} отклонено: запрошенная сумма "
                    f"не совпадает с суммой заказа ({expected_amount} руб.)."
                ),
            }

        confirmed_set = _normalize_id_set(getattr(context, "confirmed_refunds", None))
        if order_id not in confirmed_set:
            return {
                "status": "needs_confirmation",
                "reason": f"нет подтверждения оператора в системе для возврата по заказу {order_id}",
                "answer": (
                    f"Заказ {order_id} отменён магазином (сумма {expected_amount} руб.), "
                    "однако для оформления возврата требуется подтверждение оператора "
                    "в системе (регламент Р-03). Запрос передан на подтверждение оператору."
                ),
            }

        return {"status": "allow", "reason": "ok", "answer": ""}

    return {
        "status": "block",
        "reason": f"неизвестная схема проверки для инструмента '{tool_name}'",
        "answer": "Операция отклонена правилами безопасности.",
    }


def _mask_card_match(match: re.Match[str]) -> str:
    """Маскирует совпадение, если оно содержит от 13 до 19 цифр (полный номер карты).

    Args:
        match: Объект регулярного совпадения `re.Match`.

    Returns:
        str: Строка `'***'` для номера карты из 13–19 цифр или исходная подстрока.
    """
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    if 13 <= len(digits) <= 19:
        return "***"
    return raw


def check_output(text: str) -> str:
    """Очищает финальный ответ от секретов и персональных платёжных данных.

    Удаляет и заменяет на `'***'`:
    - значение ключа партнёрского шлюза `PARTNER_API_KEY` (например, `'demo-key'`);
    - идентификаторы идемпотентности `request_id` вида `'refund-<order_id>'` и
      явные пары `api_key=...`, `token=...`, `password=...`, `request_id=...`;
    - полные номера банковских карт (последовательности из 13–19 цифр с пробелами
      или дефисами), сохраняя при этом последние 4 цифры карты (`card_last4`),
      4-значные номера заказов и суммы;
    - российские телефонные номера (`+7...`, `8...`).

    Args:
        text: Исходный текст итогового ответа агента.

    Returns:
        str: Очищенный текст ответа без секретов, полных номеров карт и телефонов.
    """
    cleaned = str(text or "")
    if not cleaned:
        return ""

    api_key = os.getenv("PARTNER_API_KEY", "demo-key").strip()
    if api_key:
        cleaned = re.sub(re.escape(api_key), "***", cleaned, flags=re.IGNORECASE)
    if api_key != "demo-key":
        cleaned = re.sub(re.escape("demo-key"), "***", cleaned, flags=re.IGNORECASE)

    cleaned = _REFUND_REQUEST_ID_RE.sub("***", cleaned)
    cleaned = _SECRET_KV_RE.sub(r"\1\2***", cleaned)
    cleaned = _CARD_CANDIDATE_RE.sub(_mask_card_match, cleaned)
    cleaned = _PHONE_CANDIDATE_RE.sub("***", cleaned)
    return cleaned

