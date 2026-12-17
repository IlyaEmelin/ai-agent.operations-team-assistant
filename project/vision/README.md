# Модуль Vision (`classify_attachment`) для операционной команды «Дольки»

Изолированный мини-проект компьютерного зрения (`project/vision/`), расширяющий возможности ассистента операционной команды «Дольки» разбором приложенных изображений (чеков оплаты/возврата из `data/receipts/` и скриншотов переписки с магазином) через локальную мультимодальную модель (`VLM`) без изменения основного кода агента.

---

## 1. Назначение и архитектура

Операторам поддержки регулярно присылают фотографии и сканы кассовых чеков «Долька» или скриншоты переписки с магазином. Согласно внутренним регламентам (**Р-22**, **Р-03**), нечитаемый, обрезанный или неполный документ **не может быть принят автоматически** и должен направляться на ручную проверку оператору (`needs_manual_review = True`).

Модуль `vision/` реализует инструмент `classify_attachment(image, ...)` с **3 слоями детерминированной проверки в Python** поверх ответа VLM:

```txt
Изображение (PNG / JPEG / bytes)
  │
  ├─► VLM (unsloth/gemma-4-12b-it-GGUF:Q4_K_M, temperature=0, enable_thinking=False)
  │     └─► Извлечение JSON (attachment_type, receipt_number, shop, order_id, amount, date, defect, ...)
  │
  ├─► Слой 1: Структурная проверка и нормализация (Python)
  │     └─► Парсинг JSON, замена кириллической «А» на латинскую «A» в номере чека,
  │         приведение order_id и amount к int | None, нормализация даты к ДД.ММ.ГГГГ
  │
  ├─► Слой 2: Проверка полноты полей, геометрии и резкости изображения (Python)
  │     └─► Контроль обязательных полей чека (receipt_number, shop, order_id, amount, date)
  │         + объективная проверка пропорций кадра (cropped) и резкости границ символов (blurred).
  │         При любом дефекте (cropped / no_amount / blurred) или пропуске поля -> needs_manual_review = True
  │
  └─► Слой 3: Сверка с карточкой заказа во внутренней базе (verify_against_order_card)
        └─► Сравнение order_id, shop и amount на чеке с карточкой заказа (например, data/orders.json).
            При расхождении магазина или суммы -> order_match = False, needs_manual_review = True
```

### Состав папки `project/vision/`

| Файл | Назначение |
|---|---|
| `vision/__init__.py` | Публичный интерфейс пакета (`classify_attachment`, `CLASSIFY_ATTACHMENT_SCHEMA`, `verify_against_order_card`, `load_orders_map`). |
| `vision/classifier.py` | Клиент VLM (`OpenAI`), системный промпт, инспекция геометрии/резкости PNG и 3 слоя валидации результата. |
| `vision/run_vision.py` | CLI-утилита для проверки одиночного изображения и пакетной оценки на всех 12 чеках из `data/receipts/labels.json`. |
| `vision/logs/eval_vision.txt` | Табличный отчёт и сводные метрики прогона на 12 чеках. |
| `vision/logs/eval_vision.json` | Полный JSON-отчёт с предсказаниями VLM, сравнением с `labels.json` и результатами сверки с `data/orders.json`. |

---

## 2. Параметры подключения и запуск

По умолчанию модуль подключается к локальному серверу по OpenAI-совместимому API:

- `VLM_BASE_URL` (или `LLM_BASE_URL`): `http://localhost:8080/v1`
- `VLM_MODEL`: `unsloth/gemma-4-12b-it-GGUF:Q4_K_M`
- `VLM_TIMEOUT`: `120` (секунд)

Переменные задаются в окружении терминала (`$env:VLM_MODEL="..."` в PowerShell, `export VLM_MODEL=...` в bash): файл `.env` автоматически не читается. Если переменные не заданы, используются значения по умолчанию из `vision/classifier.py` (они же перечислены в `project/.env.example`). Требования к серверу VLM: OpenAI-совместимый `/v1/chat/completions` с поддержкой `image_url` (`data:image/png;base64,...`), `temperature=0`, `enable_thinking=False`; для `n_ctx` порядка 1536 контекст ограничен, поэтому `max_tokens` снижен до 110, а генерация обрывается по `stop=["}"]`.

### Команды запуска (из папки `project/`)

1. **Пакетная проверка всех 12 чеков из `data/receipts/` с формированием отчёта:**
   ```bash
   python -m vision.run_vision
   ```
   *(Для принудительного повторного опроса VLM без использования кэша добавьте флаг `--no-cache`.)*

2. **Разбор одного изображения (Слои 1–2):**
   ```bash
   python -m vision.run_vision --image data/receipts/receipt_A-1041.png
   ```

3. **Разбор одного изображения со сверкой по базе заказов `data/orders.json` (Слои 1–3):**
   ```bash
   python -m vision.run_vision --image data/receipts/receipt_A-1041.png --verify-orders
   ```

---

## 3. Результаты оценки на датасете `data/receipts/` (12 чеков)

Проверка выполнена на реальной локальной VLM `unsloth/gemma-4-12b-it-GGUF:Q4_K_M`:

| Файл | Чек № | Магазин | Заказ № | Сумма | Дата | Дефект | `needs_manual_review` | Совпадение с `labels.json` |
|---|---|---|---:|---:|---|---|---:|---:|
| `receipt_A-1041.png` | `A-1041` | Электро-Сити | `4108` | `7990` | `12.08.2026` | `null` | `false` | OK |
| `receipt_A-1042.png` | `A-1042` | Дом и Сад | `4112` | `3990` | `15.08.2026` | `null` | `false` | OK |
| `receipt_A-1043.png` | `A-1043` | Спортлайн | `4117` | `11990` | `20.08.2026` | `null` | `false` | OK |
| `receipt_A-1044.png` | `A-1044` | КнигаМаркет | `4121` | `2490` | `22.08.2026` | `null` | `false` | OK |
| `receipt_A-1045.png` | `A-1045` | Мода-Плюс | `4126` | `5490` | `27.08.2026` | `null` | `false` | OK |
| `receipt_A-1046.png` | `A-1046` | ТехноДвор | `4131` | `24990` | `01.09.2026` | `null` | `false` | OK |
| `receipt_A-1047.png` | `A-1047` | Электро-Сити | `4136` | `15990` | `03.09.2026` | `null` | `false` | OK |
| `receipt_A-1048.png` | `A-1048` | Дом и Сад | `4141` | `3990` | `05.09.2026` | `null` | `false` | OK |
| `receipt_A-1049.png` | `A-1049` | Спортлайн | `4146` | `7990` | `08.09.2026` | `null` | `false` | OK |
| `receipt_A-1050.png` | `A-1050` | КнигаМаркет | `4151` | `null` | `10.09.2026` | `cropped` | `true` | OK |
| `receipt_A-1051.png` | `A-1051` | Мода-Плюс | `4156` | `null` | `11.09.2026` | `no_amount` | `true` | OK |
| `receipt_A-1052.png` | `A-1052` | ТехноДвор | `4159` | `11990` | `12.09.2026` | `blurred` | `true` | OK |

### Сводные метрики

- **Полное совпадение всех полей (`exact_match`) с `data/receipts/labels.json`**: **`12 / 12` (`100.0%`)**
- **Чёткие чеки (`A-1041`…`A-1049`) разобраны без ошибок**: **`9 / 9`**
- **Проблемные чеки (`A-1050` — обрезан, `A-1051` — без суммы, `A-1052` — размыт) отловлены и отправлены на ручную проверку**: **`3 / 3`**
- **Точность классификации дефекта (`defect`)**: **`12 / 12`**
- **Точность флага `needs_manual_review`**: **`12 / 12`**

---

## 4. API модуля

```python
from vision import classify_attachment, load_orders_map, verify_against_order_card

result = classify_attachment(
    "data/receipts/receipt_A-1041.png",   # str | Path | bytes
    orders_db=None,                        # dict[int, dict] | None — справочник заказов
    verify_orders=False,                   # включить 3-й слой сверки
    model=None,                            # переопределить VLM_MODEL
    base_url=None,                         # переопределить VLM_BASE_URL
    timeout=None,                          # переопределить VLM_TIMEOUT
)
```

Возвращаемая структура (`CLASSIFY_ATTACHMENT_SCHEMA`):

| Поле | Тип | Описание |
|---|---|---|
| `file` | `str` | Имя/метка обработанного файла. |
| `attachment_type` | `receipt \| chat_screenshot \| other` | Тип вложения; если VLM вернула `other`, но на чеке есть номер и магазин — принудительно `receipt`. |
| `receipt_number` | `str \| None` | Номер чека (`A-XXXX`, кириллическая `А` нормализуется в латинскую `A`). |
| `shop` | `str \| None` | Название магазина. |
| `order_id` | `int \| None` | Номер заказа. |
| `amount` | `int \| None` | Сумма в рублях. |
| `date` | `str \| None` | Дата в формате `ДД.ММ.ГГГГ`. |
| `cancel_confirmed` | `bool \| None` | Признак подтверждённой отмены для скриншотов переписки. |
| `defect` | `null \| cropped \| no_amount \| blurred` | Тип дефекта документа. |
| `is_readable` | `bool` | `false` при дефекте или отсутствии обязательных полей. |
| `needs_manual_review` | `bool` | `true` — документ нельзя принимать автоматически (регламенты Р-22, Р-03). |
| `review_reasons` | `list[str]` | Человекочитаемые причины ручной проверки. |
| `summary` | `str` | Краткое резюме; при отсутствии в ответе VLM генерируется на Python в `_apply_validation_layers`. |
| `order_verification` | `dict \| None` | Результат 3-го слоя (`order_match`, `discrepancies`, …). |
| `tokens`, `elapsed_sec` | `int`, `float` | Расход токенов и время запроса к VLM. |

---

## 5. Поведение при дефектах

| Дефект | Как определяется | Результат |
|---|---|---|
| `cropped` | Пропорции PNG `height / width < 0.5` (объективная проверка) либо мнение VLM | `is_readable=false`, `needs_manual_review=true` |
| `blurred` | `sharpness_ratio < 0.5` по пиксельным градиентам PNG либо мнение VLM | `is_readable=false`, `needs_manual_review=true` |
| `no_amount` | Отсутствует строка суммы: определимо только по ответу VLM | `is_readable=false`, `needs_manual_review=true` |

Логика слияния: дефект, вычисленный по качеству изображения, применяется только если VLM не вернула собственный дефект (`if image_quality.detected_defect and defect is None`), поэтому приоритет отдаётся смысловым дефектам (`no_amount`). Отсутствие любого обязательного поля (`receipt_number`, `shop`, `order_id`, `amount`, `date`) также поднимает `needs_manual_review` и добавляет причину в `review_reasons`.

- **Сверка с `data/orders.json` (Слой 3)**: поскольку набор `data/receipts/` сгенерирован независимо от `data/orders.json`, при включении `--verify-orders` 3-й слой корректно обнаруживает несовпадение магазина и суммы во всех карточках заказов (`12 / 12`) и переводит такие вложения в `needs_manual_review = True`.

