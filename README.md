# Avito item-to-item recommendations

Персонализированные рекомендации объявлений по anchor item и истории пользователя.
Основная метрика - NDCG@10, дополнительная - Recall@100.
Релевантность определяется первым сообщением продавцу в течение 24 часов после общего cutoff.

Репозиторий содержит EDA, временную валидацию, baseline и коллаборативные генераторы.
Результаты baseline приведены в [отчете](reports/baseline_report.md).
Сравнение новых источников и схема пула для ранкера описаны в [отчете retrieval](reports/retrieval_report.md).

## Данные

Распакуйте публичный public_dataset.zip в `data/raw/`:

- `catalog.parquet`: item_id, microcat_id, location_id, region_id.
- `history.parquet`: user_id, item_id, event_type, event_time_offset_us и метаданные объявления.
- `requests.parquet`: request_id, user_id, anchor_item_id, anchor_view_offset_us.
- `requests_extra.parquet`: полный набор запросов для отдельного файла `answer_extra.csv` по README данных. Baseline использует основной набор.

Исходные файлы доступны отдельно у организаторов и не входят в репозиторий.
Индивидуальные наборы не используются для выбора моделей и параметров.
Идентификаторы знаковые, request_id строковый, region_id может отсутствовать.
Временные значения заданы в микросекундах относительно времени сбора.
Отрицательные значения соответствуют событиям до нуля. Публичный cutoff принят равным нулю.
Каталог используется как приближение допустимого активного снимка.

## Воспроизводимость

Проверено на Windows 11 и Python 3.14.3. Требуется Python 3.12 или новее.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/eda.py --data-dir data/raw --memory-limit 4GB --threads 4
.venv/Scripts/python.exe -m scripts.validate
.venv/Scripts/python.exe -m scripts.baseline
```

На Linux используйте `.venv/bin/python` вместо `.venv/Scripts/python.exe`.
В окружении, созданном uv без pip, зависимости можно установить через
`uv pip install --python .venv/Scripts/python.exe -r requirements.txt`.

DuckDB читает Parquet с проекцией столбцов, сохраняет агрегаты в
`artifacts/eda/analysis.duckdb` и использует `artifacts/eda/spill` для выгрузки на диск.
Лимит временных данных - 100 GB, лимит памяти DuckDB - 4 GB; RSS процесса может быть выше.
Перед запуском обеспечьте не менее 110 GB свободного места для лимита spill и рабочей базы.
Повторный запуск заменяет производные таблицы, исходные данные не изменяются.
Случайных операций нет. Выборка дубликатов задается `hash(user_id) % 100 = 0`;
для ее повторения зафиксирована версия DuckDB.

Результаты: [отчет EDA](reports/eda_report.md) и
[числовая сводка](reports/eda_summary.json). Скрипт воспроизводит оба файла.
Распределения имеют квантили p25, p50, p75, p90, p95, p99;
степени считаются по уникальным парам user-item, а не по числу событий.
Доли с порогами 1, 2, 5, 10 рассчитаны по сущностям, имеющим историю;
объявления каталога без истории учтены отдельно.
Полные дубликаты событий проверяются только на детерминированной выборке пользователей.
Все остальные основные агрегаты рассчитаны точно.

Команда `scripts.validate` подготавливает два train-среза и validation.
`scripts.baseline` использует эти срезы, выбирает вариант на validation,
оценивает выбранный вариант на local test и формирует `artifacts/baseline/answer.csv`.
Она также сохраняет агрегированные результаты в `reports/baseline_summary.json`.
Для подбора параметров используйте `python -m scripts.baseline --validation-only`.
Параметры находятся в `configs/baseline.toml`. Срезы сохраняются в дисковых базах
под `artifacts/baseline/` и повторно используются при неизменных входных файлах
и настройках временной валидации. `--work-dir` задает отдельный рабочий каталог.
Лимиты DuckDB задаются через `--memory-limit` и `--threads`.

## Генерация кандидатов

Popularity ранжирует внутри microcat-region по просмотрам, сообщениям,
взвешенным событиям или взвешенным событиям с затуханием. Нулевой score
служит fallback по метаданным группы, включая объявления без истории.
Списки групп расширяются на число возможных исключений, чтобы контакты
пользователя не вытесняли оставшихся допустимых кандидатов.
User History суммирует просмотры с затуханием, добавляет вес свежего favorite
и бонус за совпадение локации. Сравниваются RRF и приоритетное объединение,
которое сохраняет порядок User History и дополняет список из popularity.
Сохраненные списки fusion содержат source, score и rank каждого источника.

Все кандидаты должны принадлежать активному каталогу, совпадать с anchor по
microcat_id и region_id. Anchor и объявления с предыдущим first_text_message
исключаются. Просмотренные объявления разрешены. При недостатке кандидатов
выдается меньше 10 объявлений. Anchor разрешается по каталогу. Отсутствие anchor
или его региона дает пустую выдачу.
Формат ответа - UTF-8 CSV `request_id,item_ids`, до 10 уникальных ID
через пробел в порядке релевантности; равные оценки разрешаются стабильно по item_id.

## Валидация и эксперименты

Для каждого исторического cutoff T признаки и кандидаты строятся только по событиям
до T, таргеты - все подходящие first_text_message в [T,T+24h).
Последний просмотр anchor не начинает индивидуальное окно таргета.
Запрос строится по последнему просмотру пары user-item в [T-6h,T).
Выборка 50 000 пар на срез определяется хешем пары и seed до чтения таргетов.
Train cutoffs заданы за 96 и 72 часа, validation за 48 часов, local test за 24 часа.
Текущий снимок каталога ограничивает достоверность offline-оценки из-за неизвестной
исторической активности и метаданных. Точный способ отбора основных запросов
из всех подходящих пар остается неизвестным.

Recall@100 измеряет полноту генерации; NDCG@10 использует полный набор допустимых
релевантных объявлений, включая не попавшие в кандидаты.
Используется бинарная релевантность. Для пустого набора таргетов метрики равны нулю
в расчете по всем запросам. Отдельно приводятся метрики по позитивным запросам,
поскольку соглашение официального оценщика неизвестно.

## Коллаборативная генерация

```powershell
.venv/Scripts/python.exe -m scripts.validate
.venv/Scripts/python.exe -m scripts.retrieve --pilot
.venv/Scripts/python.exe -m scripts.retrieve
```

CLI открывает существующий baseline validation cache только для чтения. Cutoff и
SHA-256 набора запросов сверяются с исходным validation. При нескольких кешах
путь к нужному `slice.duckdb` задается через `--validation-db`.
Пилот использует 1 200 запросов и 2% покупателей. Полный эксперимент учитывает
всех покупателей и ограничивает историю 96 событиями на покупателя.
Настройки окон, весов, лимитов и fusion заданы в `configs/retrieval.toml`.

Co-visitation и View-to-Message строят топ соседей только для seeds из запросов.
Item CF вычисляет пересечения разреженных профилей в группах microcat-region.
Multi-seed добавляет до четырех объявлений из истории пользователя, включая
слот для недавнего favorite. Cold-start использует совпадение локации и частоту
просмотров и favorites по локациям. Все источники проходят общую фильтрацию.

Промежуточные индексы и источники сохраняются под `artifacts/retrieval/`.
Ключ кеша зависит от cutoff, параметров и версии входных файлов.
Кеш среза относится к конкретной версии Parquet. При замене входных данных
нужно подготовить соответствующий срез и подтвердить состав его запросов.
Успешный прогон записывает локальный `summary.json` с путем к проверенному
Parquet-пулу. В пуле до 300 строк на запрос. Ключ для соединения признаков -
`(split, cutoff_us, request_id, candidate_item_id)`. User и anchor берутся из
таблицы запросов по `request_id`. `source_features` содержит scores, ranks и
признаки связей по каждому источнику, который нашел кандидата, включая источники,
участвовавшие только в сравнении. Таргеты хранятся отдельно в temporal cache.
Каждый успешный экспорт сохраняется в собственном каталоге. Удалять предыдущие
пулы можно после проверки, что они не используются для обучения.

Сравнение использует весь исходный validation и Recall на фактических позициях
50, 100, 200 и 300. Local test ранее использован для baseline и зарезервирован
от повторного подбора. Новый пул предназначен для следующего этапа с ранкером.

## Supervised ranking

При наличии temporal cache и validation-пула запустите команды из корня проекта.
Если артефактов еще нет, получите срезы стандартным запуском baseline и
постройте validation-пул командой `scripts.retrieve` выше.

```powershell
.venv/Scripts/python.exe -m scripts.rank_prepare --pilot --split validation
.venv/Scripts/python.exe -m scripts.rank_prepare
.venv/Scripts/python.exe -m scripts.rank_train
.venv/Scripts/python.exe -m scripts.rank_pointwise
.venv/Scripts/python.exe -m scripts.rank_infer
.venv/Scripts/python.exe -m scripts.rank_report
```

Для пула, построенного с другим рабочим каталогом, передайте
`--retrieval-manifest <путь к summary.json>` в команды ранжирования.
CLI сверяет состав запросов, версию среза и части validation-пула. Кеши и
обучающая выборка хранятся под `artifacts/ranking/`.

Пайплайн строит item и user агрегаты по истории до cutoff. Для двух train-срезов
индексы рассчитываются по всем историческим запросам, а признаки сохраняются
для групп с позитивами и негативами. Код признаков общий для train и inference.
Модель LightGBM LambdaRank не получает идентификаторы, split или абсолютный cutoff.
Checkpoint и глубина rerank выбираются по task NDCG@10 с полными таргетами.
Замороженный вариант оценивается на всем validation и отдельно на local test.

Файл `artifacts/ranking/training_manifest.json` указывает на модель, параметры
и упорядоченную схему признаков. Inference обрабатывает запросы блоками и
записывает отдельный проверенный `artifacts/ranking/answer.csv`.
Результаты описаны в [отчете ранжирования](reports/ranking_report.md).

## Аудит и сравнение моделей

Эксперименты используют те же 50 000 validation-запросов и полный набор таргетов. Сравнение NDCG@10
с рабочим LightGBM использует парный bootstrap по пользователям. Вариант с ALS-признаками показал
0.17664 против 0.17452 у текущего ранкера. Доверительный интервал прироста включает ноль.
Лучший вариант ALS для генерации поднял Candidate Recall@300 с 0.46812 до 0.47289. Рабочий ранкер
и его CSV сохранены. Метрики и вычислительные затраты приведены в [отчете](reports/optimization_report.md).

После воспроизведения baseline, retrieval и supervised ranking выполните команды последовательно.
Для аудита нужны предыдущие CSV и замороженные артефакты соответствующих срезов. Для диагностики
отбора публичных запросов положите `requests_extra.parquet` из архива рядом с остальными Parquet.
В окружении uv без pip используйте `uv pip install --python .venv/Scripts/python.exe -r requirements-optimization.txt`.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-optimization.txt
.venv/Scripts/python.exe -m scripts.optimize_audit
.venv/Scripts/python.exe -m scripts.optimize_rank
.venv/Scripts/python.exe -m scripts.optimize_expand
.venv/Scripts/python.exe -m scripts.optimize_als --pilot-only
.venv/Scripts/python.exe -m scripts.optimize_als
.venv/Scripts/python.exe -m scripts.optimize_als_rank
.venv/Scripts/python.exe -m scripts.optimize_report
.venv/Scripts/python.exe -m pytest -q
```

Пилот ALS берет 1/25 покупателей. Полный эксперимент строит разреженную матрицу на последних 168 ч
до каждого cutoff. Модели и промежуточные файлы сохраняются в `artifacts/optimization/`.
Замеры и конфигурации экспериментов приведены в [JSON](reports/optimization_summary.json).

## Публичный CSV с ALS-признаками

Для отдельного экспорта варианта с лучшим NDCG на validation используйте готовый ALS-ранкер
и кеш публичного пула, подготовленный при запуске `scripts.rank_infer --split submission`.

```powershell
.venv/Scripts/python.exe -m scripts.optimize_blend
.venv/Scripts/python.exe -m scripts.optimize_als_submit
.venv/Scripts/python.exe -m scripts.optimize_report
```

`optimize_blend` проверяет равные веса двух ранкеров на validation. Экспорт использует ранкер
с ALS-признаками. `optimize_als_submit` обучает факторы только на истории до публичного cutoff,
затем повторяет предсказания на тех же блоках и валидирует формат и допустимость выдачи.
Файл с ALS-признаками сохраняется в `artifacts/optimization/als_submission/answer.csv`.
Файл проверенной рабочей конфигурации доступен в `artifacts/ranking/answer.csv`.

## Применение в проде

Возможный контур: offline-агрегаты и эмбеддинги, поиск внутри группы microcat-region,
получение признаков, ранжирование, затем повторная проверка активности и блокировок.
Fallback - популярные допустимые объявления группы.
Нужны обновление каталога и сообщений, контроль свежести, latency, покрытия,
доли пустых выдач и качества по временным срезам. Это проектное описание,
production-компоненты на этапе EDA не реализованы.

## Структура

- `src/data.py` - загрузка и проверка контракта данных.
- `src/eda.py` - агрегаты и оценки памяти.
- `src/report.py` - формирование отчета по агрегатам.
- `scripts/eda.py` - CLI и сохранение результатов.
- `src/temporal.py`, `src/eligibility.py`, `src/metrics.py` - срезы, ограничения и метрики.
- `src/retrieval.py`, `src/experiments.py`, `scripts/baseline.py` - генераторы, сравнение и экспорт.
- `src/collaborative.py`, `src/item_cf.py`, `src/candidate_*.py`, `scripts/retrieve.py` - коллаборативный поиск и пул кандидатов.
- `src/ranking_*.py`, `src/rank_learning.py`, `src/ranked_inference.py` - признаки, обучение и ранжирование.
- `tests/` - синтетические интеграционные проверки.
- `reports/` - агрегированные результаты без пользовательских строк.

Каталоги данных и артефактов исключены из Git. Пустые каталоги будущих компонентов
не создаются до появления реализации. В предоставленном README данных отдельные
правила раскрытия AI не указаны; при публикации нужно соблюдать полные правила задания.
