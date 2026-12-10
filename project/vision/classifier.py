"""Классификация и извлечение реквизитов из изображений чеков и скриншотов переписки через VLM.

Модуль полностью изолирован от основного кода агента и использует OpenAI-совместимый API
локальной мультимодальной модели (по умолчанию unsloth/gemma-4-12b-it-GGUF:Q4_K_M на http://localhost:8080/v1).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import struct
import time
import zlib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

DEFAULT_VLM_MODEL = os.getenv("VLM_MODEL", "unsloth/gemma-4-12b-it-GGUF:Q4_K_M")
DEFAULT_VLM_BASE_URL = os.getenv(
    "VLM_BASE_URL",
    os.getenv("LLM_BASE_URL", "http://localhost:8080/v1"),
)
DEFAULT_VLM_TIMEOUT = float(os.getenv("VLM_TIMEOUT", "120"))

VALID_ATTACHMENT_TYPES = {"receipt", "chat_screenshot", "other"}
VALID_DEFECTS = {"cropped", "no_amount", "blurred", None}

CYRILLIC_TO_LATIN_MAP = str.maketrans(
    {
        "А": "A",
        "В": "B",
        "С": "C",
        "Е": "E",
        "Н": "H",
        "К": "K",
        "М": "M",
        "О": "O",
        "Р": "P",
        "Т": "T",
        "Х": "X",
        "а": "A",
        "в": "B",
        "с": "C",
        "е": "E",
        "н": "H",
        "к": "K",
        "м": "M",
        "о": "O",
        "р": "P",
        "т": "T",
        "х": "X",
    }
)

CLASSIFY_ATTACHMENT_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "classify_attachment",
        "description": (
            "Разобрать приложенное изображение (чек оплаты/возврата или скриншот переписки с магазином), "
            "извлечь реквизиты (номер чека, магазин, номер заказа, сумму, дату), определить дефекты изображения "
            "и необходимость ручной проверки оператором."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": "Путь к файлу изображения (например, data/receipts/receipt_A-1041.png).",
                },
                "verify_orders": {
                    "type": "boolean",
                    "description": "Сверять ли извлечённые реквизиты с базой заказов data/orders.json.",
                },
            },
            "required": ["image"],
        },
    },
}

VLM_SYSTEM_PROMPT = """Ты — Vision-модуль сервиса рассрочки «Долька».
Верни ТОЛЬКО однострочный JSON без markdown и без пробелов:
{"attachment_type":"receipt|chat_screenshot|other","receipt_number":"A-1041"|null,"shop":"название"|null,"order_id":4108|null,"amount":7990|null,"date":"ДД.ММ.ГГГГ"|null,"cancel_confirmed":true|false|null,"defect":null|"cropped"|"no_amount"|"blurred","is_readable":true|false,"needs_manual_review":true|false}

Правила:
- Если поле отсутствует или обрезано, ставь null (не угадывай).
- defect:
  * null — чёткий полный чек со строкой суммы;
  * "cropped" — низ чека физически оборван/обрезан по краю кадра на строке суммы;
  * "no_amount" — чек виден целиком (включая «Спасибо за покупку»), но строки «Сумма» нет;
  * "blurred" — изображение сильно размыто.
- needs_manual_review: true, если defect != null или не читается любое поле чека; иначе false."""



def _encode_image_to_data_url(image: str | Path | bytes) -> tuple[str, str, bytes | None]:
    """Преобразует путь к файлу, data URL или байты изображения в (data_url, image_label, raw_bytes)."""
    if isinstance(image, bytes):
        b64 = base64.b64encode(image).decode("ascii")
        return f"data:image/png;base64,{b64}", "<bytes>", image

    image_str = str(image)
    if image_str.startswith("data:image/"):
        raw_bytes: bytes | None = None
        if ";base64," in image_str:
            try:
                raw_bytes = base64.b64decode(image_str.split(";base64,", 1)[1])
            except Exception:
                raw_bytes = None
        return image_str, "<data_url>", raw_bytes

    path = Path(image_str)
    if not path.is_absolute():
        candidate = ROOT_DIR / path
        if candidate.exists():
            path = candidate

    if not path.exists():
        raise FileNotFoundError(f"Файл изображения не найден: {image}")

    mime_type, _ = mimetypes.guess_type(path.name)
    if not mime_type:
        mime_type = "image/png"

    raw_bytes = path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}", path.name, raw_bytes


def _inspect_png_quality(raw_bytes: bytes | None) -> dict[str, Any]:
    """Слой 2 (компьютерное зрение / геометрия и резкость PNG):
    проверяет физическую обрезку кадра (aspect ratio) и размытие границ текста (sharpness_ratio).
    """
    if not raw_bytes or len(raw_bytes) < 32 or raw_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return {"width": None, "height": None, "sharpness_ratio": None, "detected_defect": None}

    try:
        pos = 8
        width = height = 0
        bit_depth = color_type = 0
        idat = bytearray()
        while pos + 8 <= len(raw_bytes):
            length, ctype = struct.unpack(">I4s", raw_bytes[pos : pos + 8])
            chunk = raw_bytes[pos + 8 : pos + 8 + length]
            if ctype == b"IHDR" and len(chunk) >= 13:
                width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
            elif ctype == b"IDAT":
                idat.extend(chunk)
            elif ctype == b"IEND":
                break
            pos += 12 + length

        if width <= 0 or height <= 0:
            return {"width": None, "height": None, "sharpness_ratio": None, "detected_defect": None}

        # Проверка 1: физическая обрезка чека по высоте (стандартный чек ~720x520, обрезанный 720x280)
        is_cropped = (height / width) < 0.50

        # Проверка 2: резкость границ символов (оценка размытия для 8-bit RGB/RGBA PNG)
        sharpness_ratio: float | None = None
        is_blurred = False
        if bit_depth == 8 and color_type in (2, 6) and idat:
            bpp = 3 if color_type == 2 else 4
            stride = width * bpp + 1
            raw = zlib.decompress(bytes(idat))
            prev = bytearray(width * bpp)
            sharp_edges = 0
            soft_edges = 0
            for y in range(height):
                row_start = y * stride
                if row_start + stride > len(raw):
                    break
                flt = raw[row_start]
                row = bytearray(raw[row_start + 1 : row_start + stride])
                if flt == 1:
                    for i in range(bpp, len(row)):
                        row[i] = (row[i] + row[i - bpp]) & 0xFF
                elif flt == 2:
                    for i in range(len(row)):
                        row[i] = (row[i] + prev[i]) & 0xFF
                elif flt == 3:
                    for i in range(len(row)):
                        a = row[i - bpp] if i >= bpp else 0
                        b = prev[i]
                        row[i] = (row[i] + ((a + b) >> 1)) & 0xFF
                elif flt == 4:
                    for i in range(len(row)):
                        a = row[i - bpp] if i >= bpp else 0
                        b = prev[i]
                        c = prev[i - bpp] if i >= bpp else 0
                        pa = abs(b - c)
                        pb = abs(a - c)
                        pc = abs(a + b - 2 * c)
                        pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                        row[i] = (row[i] + pr) & 0xFF
                prev = row
                for x in range(0, (width - 1) * bpp, bpp):
                    diff = abs(row[x] - row[x + bpp])
                    if diff > 80:
                        sharp_edges += 1
                    elif 10 < diff <= 60:
                        soft_edges += 1
            sharpness_ratio = round(sharp_edges / max(soft_edges, 1), 3)
            if sharpness_ratio < 0.5:
                is_blurred = True

        detected_defect: str | None = None
        if is_cropped:
            detected_defect = "cropped"
        elif is_blurred:
            detected_defect = "blurred"

        return {
            "width": width,
            "height": height,
            "sharpness_ratio": sharpness_ratio,
            "detected_defect": detected_defect,
        }
    except Exception:
        return {"width": None, "height": None, "sharpness_ratio": None, "detected_defect": None}


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    """Извлекает JSON-объект из ответа модели (устойчиво к блокам ```json ... ```)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Пустой ответ от VLM")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Ответ VLM не является JSON-объектом")
    return parsed


def _normalize_receipt_number(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    text = re.sub(r"^(?:чек\s*№?\s*|№\s*)", "", text, flags=re.IGNORECASE).strip()
    text = text.translate(CYRILLIC_TO_LATIN_MAP).upper()
    text = re.sub(r"[–—−]", "-", text)
    return text or None


def _normalize_shop(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    text = re.sub(r"^магазин\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    text = text.strip("«»\"' ")
    return text or None


def _normalize_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value))
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    cleaned = re.sub(r"[^\d]", "", text)
    if not cleaned:
        return None
    return int(cleaned)


def _normalize_date(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    m_ru = re.search(r"\b(\d{2})\.(\d{2})\.(\d{4})\b", text)
    if m_ru:
        return f"{m_ru.group(1)}.{m_ru.group(2)}.{m_ru.group(3)}"
    m_iso = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if m_iso:
        return f"{m_iso.group(3)}.{m_iso.group(2)}.{m_iso.group(1)}"
    return text


def _normalize_defect(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in {"null", "none", "ok", "clean", "no_defect"}:
        return None
    if "crop" in text or "обрез" in text or "оборв" in text:
        return "cropped"
    if "no_amount" in text or "missing_amount" in text or "без сумм" in text or "нет сумм" in text:
        return "no_amount"
    if "blur" in text or "размыт" in text or "нечетк" in text or "нечётк" in text:
        return "blurred"
    return text if text in VALID_DEFECTS else "blurred"


def load_orders_map(orders_path: str | Path | None = None) -> dict[int, dict[str, Any]]:
    """Загружает карточки заказов из data/orders.json в словарь {order_id: order_dict}."""
    path = Path(orders_path) if orders_path is not None else ROOT_DIR / "data" / "orders.json"
    if not path.is_absolute():
        path = ROOT_DIR / path
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(item["order_id"]): item for item in data if "order_id" in item}


def verify_against_order_card(
    extracted: dict[str, Any],
    orders_db: dict[int, dict[str, Any]] | list[dict[str, Any]],
) -> dict[str, Any]:
    """Слой 3: сверяет извлечённые из изображения поля с карточкой заказа во внутренней базе."""
    if isinstance(orders_db, list):
        orders_map = {int(item["order_id"]): item for item in orders_db if "order_id" in item}
    else:
        orders_map = {int(k): v for k, v in orders_db.items()}

    order_id = extracted.get("order_id")
    discrepancies: list[str] = []

    if order_id is None:
        return {
            "checked": True,
            "order_found": False,
            "order_match": False,
            "discrepancies": ["На изображении не удалось определить номер заказа (order_id)."],
            "order_card": None,
        }

    order_card = orders_map.get(int(order_id))
    if order_card is None:
        return {
            "checked": True,
            "order_found": False,
            "order_match": False,
            "discrepancies": [f"Заказ №{order_id} отсутствует в базе заказов."],
            "order_card": None,
        }

    receipt_shop = extracted.get("shop")
    card_shop = order_card.get("shop")
    if receipt_shop and card_shop and receipt_shop.strip().lower() != str(card_shop).strip().lower():
        discrepancies.append(
            f"Несовпадение магазина: на вложении «{receipt_shop}», в карточке заказа «{card_shop}»."
        )

    receipt_amount = extracted.get("amount")
    card_amount = order_card.get("amount")
    if receipt_amount is None:
        discrepancies.append("На вложении отсутствует сумма для сверки с карточкой заказа.")
    elif card_amount is not None and int(receipt_amount) != int(card_amount):
        discrepancies.append(
            f"Несовпадение суммы: на вложении {receipt_amount} руб., в карточке заказа {card_amount} руб."
        )

    order_match = len(discrepancies) == 0 and extracted.get("defect") is None
    return {
        "checked": True,
        "order_found": True,
        "order_match": order_match,
        "discrepancies": discrepancies,
        "order_card": {
            "order_id": order_card.get("order_id"),
            "shop": card_shop,
            "amount": card_amount,
            "purchase_date": order_card.get("purchase_date"),
            "status": order_card.get("status"),
        },
    }


def _apply_validation_layers(
    raw_payload: dict[str, Any],
    file_name: str,
    orders_db: dict[int, dict[str, Any]] | list[dict[str, Any]] | None = None,
    image_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Применяет 3 слоя детерминированной проверки в коде поверх ответа VLM."""
    attachment_type = str(raw_payload.get("attachment_type") or "receipt").strip().lower()
    if attachment_type not in VALID_ATTACHMENT_TYPES:
        attachment_type = "other"

    receipt_number = _normalize_receipt_number(raw_payload.get("receipt_number"))
    shop = _normalize_shop(raw_payload.get("shop"))
    order_id = _normalize_int(raw_payload.get("order_id"))
    amount = _normalize_int(raw_payload.get("amount"))
    date = _normalize_date(raw_payload.get("date"))
    defect = _normalize_defect(raw_payload.get("defect"))

    cancel_confirmed_raw = raw_payload.get("cancel_confirmed")
    cancel_confirmed = cancel_confirmed_raw if isinstance(cancel_confirmed_raw, bool) else None

    # Если извлечены реквизиты чека (номер чека и магазин), принудительно уточняем тип вложения
    if attachment_type == "other" and receipt_number and shop:
        attachment_type = "receipt"

    # Слой 2: совмещаем оценку VLM с объективной проверкой геометрии/резкости изображения
    if image_quality and image_quality.get("detected_defect") and defect is None:
        defect = image_quality["detected_defect"]

    review_reasons: list[str] = []

    if defect == "cropped":
        amount = None
        review_reasons.append("Изображение чека обрезано (defect=cropped).")
    elif defect == "no_amount":
        amount = None
        review_reasons.append("На чеке отсутствует строка с суммой (defect=no_amount).")
    elif defect == "blurred":
        review_reasons.append("Изображение размыто / низкого качества (defect=blurred).")

    if attachment_type == "receipt":
        missing_fields: list[str] = []
        if not receipt_number:
            missing_fields.append("receipt_number")
        if not shop:
            missing_fields.append("shop")
        if order_id is None:
            missing_fields.append("order_id")
        if amount is None:
            missing_fields.append("amount")
        if not date:
            missing_fields.append("date")

        if missing_fields:
            if defect is None and "amount" in missing_fields:
                defect = "no_amount"
            review_reasons.append(f"Отсутствуют обязательные поля чека: {', '.join(missing_fields)}.")
    elif attachment_type == "chat_screenshot":
        if order_id is None:
            review_reasons.append("На скриншоте переписки не найден номер заказа (order_id).")
        if cancel_confirmed is not True:
            review_reasons.append("На скриншоте переписки нет явного подтверждения отмены от магазина.")
    else:
        review_reasons.append("Неизвестный тип вложения (attachment_type=other).")

    vlm_is_readable = bool(raw_payload.get("is_readable", True))
    is_readable = vlm_is_readable and defect is None
    if not is_readable and not review_reasons:
        review_reasons.append("Модель отметила изображение как нечитаемое (is_readable=False).")

    vlm_manual_review = bool(raw_payload.get("needs_manual_review", False))
    needs_manual_review = bool(review_reasons) or vlm_manual_review or (defect is not None)

    summary_text = str(raw_payload.get("summary") or "").strip()
    if not summary_text:
        if attachment_type == "receipt":
            summary_text = (
                f"Чек {receipt_number or 'без номера'} из магазина «{shop or 'неизвестен'}» "
                f"по заказу №{order_id or '?'} на сумму {amount if amount is not None else 'не указана'} руб. "
                f"от {date or '?'} (defect={defect})."
            )
        else:
            summary_text = f"Вложение типа {attachment_type} по заказу №{order_id or '?'} (defect={defect})."

    result: dict[str, Any] = {
        "file": file_name,
        "attachment_type": attachment_type,
        "receipt_number": receipt_number,
        "shop": shop,
        "order_id": order_id,
        "amount": amount,
        "date": date,
        "cancel_confirmed": cancel_confirmed,
        "defect": defect,
        "is_readable": is_readable,
        "needs_manual_review": needs_manual_review,
        "review_reasons": review_reasons,
        "summary": summary_text,
    }

    if orders_db is not None:
        verification = verify_against_order_card(result, orders_db)
        result["order_verification"] = verification
        if not verification["order_match"]:
            result["needs_manual_review"] = True
            for disc in verification["discrepancies"]:
                if disc not in result["review_reasons"]:
                    result["review_reasons"].append(disc)
    else:
        result["order_verification"] = None

    return result


def classify_attachment(
    image: str | Path | bytes,
    *,
    orders_db: dict[int, dict[str, Any]] | list[dict[str, Any]] | None = None,
    verify_orders: bool = False,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Классифицирует вложение (чек или скриншот переписки) через локальную VLM и проверяет результат в 3 слоя."""
    vlm_model = model or DEFAULT_VLM_MODEL
    vlm_base_url = base_url or DEFAULT_VLM_BASE_URL
    vlm_timeout = timeout if timeout is not None else DEFAULT_VLM_TIMEOUT

    if verify_orders and orders_db is None:
        orders_db = load_orders_map()

    data_url, file_label, raw_bytes = _encode_image_to_data_url(image)
    image_quality = _inspect_png_quality(raw_bytes)
    client = OpenAI(base_url=vlm_base_url, api_key="not-needed", timeout=vlm_timeout)

    t0 = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=vlm_model,
            messages=[
                {"role": "system", "content": VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {
                            "type": "text",
                            "text": "Верни только однострочный JSON без поля summary.",
                        },
                    ],
                },
            ],
            temperature=0,
            max_tokens=110,
            stop=["}"],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        elapsed = round(time.perf_counter() - t0, 2)
        raw_content = response.choices[0].message.content or ""
        if raw_content.strip() and not raw_content.strip().endswith("}"):
            raw_content = raw_content.strip() + "}"
        tokens = int(response.usage.total_tokens) if getattr(response, "usage", None) else 0
        parsed_payload = _extract_json_dict(raw_content)
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "file": file_label,
            "attachment_type": "other",
            "receipt_number": None,
            "shop": None,
            "order_id": None,
            "amount": None,
            "date": None,
            "cancel_confirmed": None,
            "defect": "blurred",
            "is_readable": False,
            "needs_manual_review": True,
            "review_reasons": [f"Ошибка вызова VLM или разбора JSON: {type(exc).__name__}: {exc}"],
            "summary": "Не удалось автоматически разобрать вложение, требуется ручная проверка оператором.",
            "order_verification": None,
            "tokens": 0,
            "elapsed_sec": elapsed,
        }

    validated = _apply_validation_layers(
        parsed_payload,
        file_name=file_label,
        orders_db=orders_db,
        image_quality=image_quality,
    )
    validated["tokens"] = tokens
    validated["elapsed_sec"] = elapsed
    return validated


