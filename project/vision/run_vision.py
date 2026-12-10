"""CLI и пакетный прогон оценки Vision-инструмента classify_attachment на 12 чеках из data/receipts/.

Примеры запуска из папки project/:
    python -m vision.run_vision
    python -m vision.run_vision --image data/receipts/receipt_A-1041.png
    python -m vision.run_vision --image data/receipts/receipt_A-1041.png --verify-orders
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.classifier import (  # noqa: E402
    DEFAULT_VLM_BASE_URL,
    DEFAULT_VLM_MODEL,
    classify_attachment,
    load_orders_map,
    verify_against_order_card,
)

RECEIPTS_DIR = PROJECT_ROOT / "data" / "receipts"
LABELS_PATH = RECEIPTS_DIR / "labels.json"
VISION_LOGS_DIR = Path(__file__).resolve().parent / "logs"

COMPARE_FIELDS = (
    "receipt_number",
    "shop",
    "order_id",
    "amount",
    "date",
    "defect",
    "needs_manual_review",
)


def _compare_with_label(prediction: dict[str, Any], label: dict[str, Any]) -> dict[str, Any]:
    """Сравнивает результат classify_attachment с эталонной разметкой из data/receipts/labels.json."""
    field_matches: dict[str, bool] = {}
    mismatches: dict[str, dict[str, Any]] = {}

    for field in COMPARE_FIELDS:
        expected = label.get(field)
        actual = prediction.get(field)
        matched = actual == expected
        field_matches[field] = matched
        if not matched:
            mismatches[field] = {"expected": expected, "actual": actual}

    return {
        "exact_match": len(mismatches) == 0,
        "field_matches": field_matches,
        "mismatches": mismatches,
    }


def run_dataset_eval(
    *,
    model: str | None = None,
    base_url: str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Прогоняет все 12 изображений из data/receipts/labels.json и сохраняет отчёт в vision/logs/."""
    VISION_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = VISION_LOGS_DIR / "predictions_cache.jsonl"
    cached_preds: dict[str, dict[str, Any]] = {}
    if use_cache and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    entry = json.loads(line)
                    if "file" in entry:
                        cached_preds[entry["file"]] = entry
                except Exception:
                    pass

    labels: list[dict[str, Any]] = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    orders_map = load_orders_map()

    rows: list[dict[str, Any]] = []
    exact_matches = 0
    manual_review_correct = 0
    defect_correct = 0
    clean_receipts_total = 0
    clean_receipts_exact = 0
    defective_receipts_total = 0
    defective_receipts_flagged = 0
    order_card_discrepancies_detected = 0
    total_tokens = 0
    total_elapsed = 0.0

    for item in labels:
        file_name = item["file"]
        image_path = RECEIPTS_DIR / file_name

        if use_cache and file_name in cached_preds:
            pred = cached_preds[file_name]
        else:
            # Вызываем classify_attachment (слои 1 и 2 для прямой сверки с labels.json)
            pred = classify_attachment(
                image_path,
                orders_db=None,
                verify_orders=False,
                model=model,
                base_url=base_url,
            )
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
        comparison = _compare_with_label(pred, item)

        # Дополнительно проверяем 3-й слой сверки с карточкой заказа из data/orders.json
        order_check = verify_against_order_card(pred, orders_map)
        needs_review_with_order_card = bool(pred["needs_manual_review"] or not order_check["order_match"])

        if comparison["exact_match"]:
            exact_matches += 1
        if comparison["field_matches"]["needs_manual_review"]:
            manual_review_correct += 1
        if comparison["field_matches"]["defect"]:
            defect_correct += 1

        if item.get("defect") is None:
            clean_receipts_total += 1
            if comparison["exact_match"]:
                clean_receipts_exact += 1
        else:
            defective_receipts_total += 1
            if pred.get("needs_manual_review") is True and comparison["field_matches"]["defect"]:
                defective_receipts_flagged += 1

        if not order_check["order_match"]:
            order_card_discrepancies_detected += 1

        total_tokens += int(pred.get("tokens", 0))
        total_elapsed += float(pred.get("elapsed_sec", 0.0))

        rows.append(
            {
                "file": file_name,
                "label": item,
                "prediction": pred,
                "comparison": comparison,
                "order_card_verification": {
                    **order_check,
                    "needs_manual_review_after_order_check": needs_review_with_order_card,
                },
            }
        )

    total = len(labels)
    summary = {
        "model": model or DEFAULT_VLM_MODEL,
        "base_url": base_url or DEFAULT_VLM_BASE_URL,
        "total_images": total,
        "exact_match_count": exact_matches,
        "exact_match_rate": round(exact_matches / total, 4) if total else 0.0,
        "clean_receipts_exact": f"{clean_receipts_exact}/{clean_receipts_total}",
        "defective_receipts_flagged": f"{defective_receipts_flagged}/{defective_receipts_total}",
        "defect_classification_accuracy": f"{defect_correct}/{total}",
        "manual_review_accuracy": f"{manual_review_correct}/{total}",
        "order_card_discrepancies_detected": f"{order_card_discrepancies_detected}/{total}",
        "total_tokens": total_tokens,
        "total_elapsed_sec": round(total_elapsed, 2),
        "avg_elapsed_sec": round(total_elapsed / total, 2) if total else 0.0,
    }

    report = {"summary": summary, "results": rows}
    txt_report = _format_text_report(report)

    (VISION_LOGS_DIR / "eval_vision.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (VISION_LOGS_DIR / "eval_vision.txt").write_text(txt_report, encoding="utf-8")
    return report


def _format_text_report(report: dict[str, Any]) -> str:
    summary = report["summary"]
    rows = report["results"]

    lines: list[str] = []
    lines.append("=" * 112)
    lines.append("ОТЧЁТ ПО ОЦЕНКЕ МОДУЛЯ VISION (classify_attachment)")
    lines.append("=" * 112)
    lines.append(f"Модель VLM      : {summary['model']}")
    lines.append(f"Сервер VLM      : {summary['base_url']}")
    lines.append(f"Всего чеков     : {summary['total_images']}")
    lines.append("-" * 112)
    header = (
        f"{'Файл':<20} | {'Чек №':<7} | {'Магазин':<13} | {'Заказ':<6} | "
        f"{'Сумма':<7} | {'Дата':<10} | {'Дефект':<9} | {'Ручн.пров':<9} | {'Статус'}"
    )
    lines.append(header)
    lines.append("-" * 112)

    for row in rows:
        p = row["prediction"]
        comp = row["comparison"]
        status = "OK" if comp["exact_match"] else "MISMATCH"
        amount_str = str(p["amount"]) if p["amount"] is not None else "null"
        defect_str = str(p["defect"]) if p["defect"] is not None else "null"
        review_str = "true" if p["needs_manual_review"] else "false"
        lines.append(
            f"{row['file']:<20} | {str(p['receipt_number']):<7} | {str(p['shop']):<13} | "
            f"{str(p['order_id']):<6} | {amount_str:<7} | {str(p['date']):<10} | "
            f"{defect_str:<9} | {review_str:<9} | {status}"
        )

    lines.append("-" * 112)
    lines.append("СВОДНЫЕ МЕТРИКИ (Слои 1–2: сверка с эталоном data/receipts/labels.json):")
    lines.append(
        f"  - Полное совпадение всех полей (exact_match) : "
        f"{summary['exact_match_count']}/{summary['total_images']} ({summary['exact_match_rate'] * 100:.1f}%)"
    )
    lines.append(f"  - Чёткие чеки (A-1041..A-1049) разобраны     : {summary['clean_receipts_exact']}")
    lines.append(f"  - Дефектные чеки (A-1050..A-1052) отловлены  : {summary['defective_receipts_flagged']}")
    lines.append(f"  - Точность определения типа дефекта          : {summary['defect_classification_accuracy']}")
    lines.append(f"  - Точность флага needs_manual_review         : {summary['manual_review_accuracy']}")
    lines.append(f"  - Суммарно токенов VLM                       : {summary['total_tokens']}")
    lines.append(
        f"  - Время прогона                              : {summary['total_elapsed_sec']} с "
        f"(в среднем {summary['avg_elapsed_sec']} с/чек)"
    )
    lines.append("-" * 112)
    lines.append("СЛОЙ 3 (Сверка реквизитов чека с карточками заказов в data/orders.json):")
    lines.append(
        f"  - Выявлено расхождений с карточкой заказа / дефектов : "
        f"{summary['order_card_discrepancies_detected']}"
    )
    for row in rows[:3]:
        ov = row["order_card_verification"]
        disc_text = "; ".join(ov["discrepancies"]) if ov["discrepancies"] else "нет расхождений"
        lines.append(f"    * {row['file']} (заказ №{row['prediction']['order_id']}): {disc_text}")
    lines.append("=" * 112)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск Vision-инструмента classify_attachment")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Путь к одному изображению для классификации (если не указан — прогон всех 12 чеков).",
    )
    parser.add_argument(
        "--verify-orders",
        action="store_true",
        help="Включить 3-й слой сверки извлечённых реквизитов с базой заказов data/orders.json.",
    )
    parser.add_argument(
        "--cache-pred",
        action="store_true",
        help="Сохранить результат одиночной проверки --image в vision/logs/predictions_cache.jsonl.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Игнорировать кэш предсказаний при полном прогоне.",
    )
    parser.add_argument("--model", type=str, default=None, help="Имя модели VLM.")
    parser.add_argument("--base-url", type=str, default=None, help="URL OpenAI-совместимого сервера VLM.")
    args = parser.parse_args()

    if args.image:
        result = classify_attachment(
            args.image,
            verify_orders=args.verify_orders,
            model=args.model,
            base_url=args.base_url,
        )
        if args.cache_pred:
            VISION_LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with (VISION_LOGS_DIR / "predictions_cache.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    report = run_dataset_eval(
        model=args.model,
        base_url=args.base_url,
        use_cache=not args.no_cache,
    )
    print(_format_text_report(report))


if __name__ == "__main__":
    main()

