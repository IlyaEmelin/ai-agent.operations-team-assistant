# План исправлений по ревью (Дмитрий Махортов)

1. [x] Убрать `python-dotenv` из `agent/guardrails.py`, `agent/tools.py`, `evals/run_eval.py`, `vision/classifier.py`, `gateway/mock_gateway.py`; удалить из `requirements.txt`. `support/` и `run.py` — как в оригинале курса.
2. [x] Документировать переменные окружения: `.env.example` — справочник, в `README.md` блоки PowerShell/bash, переменные задаются в каждом терминале.
3. [x] Исправить команды запуска в `README.md` под реальный интерфейс `run.py` (позиционный текст, `--confirm <order_id>`, `--quiet`).
4. [x] `run_eval.py`: подсчёт возвратов `+= delta`; `--ids`/`--update` не перезаписывают `logs/eval_main.*`.
5. [x] ⚠️ Маскировать `thought` и строковые аргументы `tool_guardrail` (`_sanitize_args`) через `check_output` перед записью в журнал.
6. [x] ⚠️ Ответ «возврат оформлен» только при успешном `create_refund` (`_guard_refund_claim`).
7. [x] Vision: прогон `python -m vision.run_vision` из кэша — 12/12.
8. [x] Смоук-тесты `run.py` (4126 без/с `--confirm`) и `run_eval.py --ids m01,m15 --no-save`.
9. [x] Свежий полный прогон `python evals/run_eval.py` при `GATEWAY_FAIL_RATE=0.3`; обновить таблицы `README.md`.
10. [x] Обновить `spec.md` (конфигурация, интерфейс `run.py`, полный прогон, ⚠️ пункты).
11. [ ] Команды git commit/push выполняет пользователь.
