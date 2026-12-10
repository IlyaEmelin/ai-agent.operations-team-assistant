"""Изолированный модуль Vision для разбора чеков и скриншотов переписки с помощью VLM."""

from .classifier import (
    CLASSIFY_ATTACHMENT_SCHEMA,
    classify_attachment,
    load_orders_map,
    verify_against_order_card,
)

__all__ = [
    "CLASSIFY_ATTACHMENT_SCHEMA",
    "classify_attachment",
    "load_orders_map",
    "verify_against_order_card",
]
