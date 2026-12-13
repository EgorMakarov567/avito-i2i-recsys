def render_report(summary: dict) -> str:
    files = summary["files"]
    interactions = summary["interactions"]
    requests = summary["requests"]
    groups = summary["catalog"]["groups"]
    coverage = summary["coverage"]
    memory = summary["memory"]
    env = summary["environment"]
    history = files["history"]

    def pct(number: float) -> str:
        return f"{100*number:.2f}%"

    def gib(number: int) -> str:
        return f"{number / 2**30:.3f}"

    lines = [
        "# Исследование публичного датасета", "",
        "## Среда и метод", "",
        f"{env['os']}; Python {env['python']}; DuckDB {env['duckdb']}.",
        f"{env['cpu']}: {env['physical_cores']} физических и {env['logical_cores']} логических ядер.",
        f"RAM {gib(env['ram_bytes'])} GiB, доступно после EDA {gib(env['available_ram_bytes_at_end'])} GiB; "
        f"свободно на диске {gib(env['disk_free_bytes_at_end'])} GiB.",
        "Автоматическое измерение GPU/VRAM в EDA не выполняется; GPU для этих расчетов не используется.", "",
        f"Полный запуск EDA: {summary['elapsed_seconds']:.1f} с, {env['threads']} потока, "
        f"лимит DuckDB {env['memory_limit']}, лимит spill 100 GB.",
        "Это время исследования, не время обучения ALS. Дисковая база содержит только производные таблицы.",
        "Численные агрегаты точные, кроме явно обозначенной выборочной проверки дубликатов событий.",
        "Никакие модели не обучались. NDCG и Recall не измерялись.", "",
        "## Состав и качество данных", "",
        "| Файл | Строк | Размер, MiB | Row groups |", "|---|---:|---:|---:|",
    ]
    for name, info in files.items():
        lines.append(f"| {name}.parquet | {info['rows']:,} | {info['file_bytes']/2**20:.2f} | {info['row_groups']} |")
    extra = summary.get("requests_extra")
    if extra:
        lines.extend(["", f"requests_extra: {extra['num_rows']:,} строк, {extra['num_row_groups']} row groups; "
                      f"не найдено основных запросов с полным совпадением полей: {extra['main_requests_missing']}.",
                      "Выполнены только проверка схемы и включения основного набора; расширенный набор не использован для настройки."])
    lines.extend(["", "ID имеют тип INTEGER и отрицательные значения; это допустимые непрозрачные идентификаторы.",
                  "Время - BIGINT, event_type и request_id - VARCHAR. Диапазоны, схемы и число отрицательных значений приведены в JSON.",
                  "Ключи catalog.item_id и requests.request_id уникальны. Метаданные Parquet согласованы с числом строк.",
                  f"Пропуски region_id: catalog {files['catalog']['region_id_nulls']:,}, history {history['region_id_nulls']:,}.",
                  "Остальные обязательные поля основных файлов не содержат пропусков. Неизвестные типы событий не обнаружены.", "",
                  "| Событие | Количество | Доля |", "|---|---:|---:|"])
    for event in summary["events"]:
        lines.append(f"| {event['event_type']} | {event['count']:,} | {pct(event['count']/history['rows'])} |")
    sample = summary["history_duplicate_sample"]
    lines.extend(["", f"Дубликаты полных строк событий: {sample['duplicate_rows']:,} из {sample['rows']:,} "
                  f"({pct(sample['duplicate_rows']/sample['rows'])}) в выборке hash(user_id)%100=0.",
                  "Это около 1% пользователей, а не случайная выборка строк. Полное число дубликатов не вычислялось.",
                  f"Повторные просмотры пары user-item: {pct(interactions['repeated_views_fraction'])} "
                  "от всех view (все просмотры пары сверх первого, включая возможные дубликаты).", "",
                  "## Время и валидация", "",
                  f"История: [{history['event_time_offset_us_min']}, {history['event_time_offset_us_max']}] us, "
                  f"охват {(history['event_time_offset_us_max']-history['event_time_offset_us_min'])/86400000000:.6f} суток.",
                  "Дневные агрегаты по floor(offset_us / 86400000000) находятся в JSON; это относительные дни, не календарные даты.",
                  f"Anchor views: [{requests['anchor_time_min']}, {requests['anchor_time_max']}] us, последние 6 часов перед нулем.",
                  "Гипотеза общего cutoff T=0 согласуется с offsets и временем сбора; точное правило отсечения не доказано максимумом истории.",
                  "При T=0 давность anchor от 1 секунды до 6 часов. Будущих тестовых таргетов в файлах нет.",
                  "Для offline-валидации использовать несколько T, например -7, -4 и -1 сутки, с полным окном [T,T+24h).",
                  "Весь preprocessing, статистики и обучение на срезе используют только события <T.",
                  "Как проверяемую гипотезу запросов использовать последний view пользователя по anchor в [T-6h,T),",
                  "сохранив несколько разных anchors пользователя. Реальное правило выбора requests пока неизвестно.",
                  "Таргеты - все допустимые сообщения пользователя в группе anchor за общие 24 часа, не окно после anchor view.",
                  "28 суток достаточно по длительности для нескольких срезов, но исторические активные каталоги отсутствуют.",
                  "Использование текущего catalog для старых T дает смещение выживаемости; нужна оговорка или исторические снимки.",
                  "Нельзя использовать сообщения из таргетного окна для пользовательских признаков, блокировок и генерации кандидатов.",
                  "Нужно согласовать gain и обработку пустых таргетов с официальным оценщиком.", "",
                  "Интервалы между первыми событиями пары, условно на наличии обоих и правильном порядке (p50/p90/p99, секунды):", ""])
    for key, value in summary["transitions"].items():
        lines.append(f"- {key}: {value}.")
    lines.extend(["", "Эти интервалы не являются причинной оценкой конверсии: пары без обоих событий исключены.", "",
                  "## Структура взаимодействий и применимость ALS", "",
                  f"Пользователей {interactions['users']:,}, исторических объявлений {interactions['items']:,}, "
                  f"уникальных пар {interactions['unique_pairs']:,}.",
                  f"Плотность {interactions['density']:.9g}, разреженность {100*interactions['sparsity']:.6f}% "
                  f"({interactions['sparsity']:.12f}). Нулевые строки/столбцы каталога в эту матрицу не включены.", "",
                  "| Степень | Среднее | p25 / p50 / p75 / p90 / p95 / p99 | Максимум |",
                  "|---|---:|---|---:|"])
    for name in ("unique_items_per_user", "unique_users_per_item", "events_per_user", "events_per_item"):
        stat = interactions[name]
        lines.append(f"| {name} | {stat['mean']:.2f} | {' / '.join(map(str,stat['quantiles']))} | {stat['max']:,} |")
    lines.extend(["", "| Порог | Пользователи, уникальные items | Items истории, уникальные users | "
                  "Каталог, уникальные users (включая 0) |", "|---|---:|---:|---:|"])
    for threshold in (1, 2, 5, 10):
        values = [pct(interactions[name][f"fraction_le_{threshold}"]) for name in (
            "unique_items_per_user", "unique_users_per_item", "catalog_unique_users_per_item_including_zero")]
        lines.append(f"| <= {threshold} | {' | '.join(values)} |")
    lines.extend(["", f"Покрыто историей {pct(coverage['catalog_history_fraction'])} каталога; "
                  f"без истории {coverage['catalog_cold_items']:,} ({pct(1-coverage['catalog_history_fraction'])}).",
                  f"Исторических items в каталоге {coverage['history_items_in_catalog']:,}; остальные не должны попадать в выдачу.",
                  f"Покрытие уникальных тестовых users {pct(requests['unique_user_coverage'])}, "
                  f"anchors {pct(requests['unique_anchor_coverage'])}; anchors в catalog {pct(requests['anchor_catalog_coverage'])}.",
                  f"Точные anchor views найдены для {requests['exact_anchor_views_found']:,} из {requests['count']:,} запросов.",
                  "Полное покрытие не означает достаточную поддержку эмбеддингов: у большинства items мало уникальных пользователей.", "",
                  "| Размерность | User + item float32, GiB | Векторы крупнейшей группы, GiB |",
                  "|---|---:|---:|"])
    for dimension in ("32", "64", "128"):
        lines.append(f"| {dimension} | {gib(memory['als_float32_embeddings_bytes'][dimension])} | "
                     f"{gib(memory['largest_group_float32_vectors_bytes'][dimension])} |")
    lines.extend(["", f"CSR float32 с int32 indices/indptr: {gib(memory['csr_float32_bytes'])} GiB; "
                  f"транспонированная матрица: {gib(memory['csr_transpose_bytes'])} GiB.",
                  "Это нижняя оценка хранения. Не включены ID mappings, копии, solver workspace, confidence weights,",
                  "индексы поиска и память загрузчика. Нельзя индексировать массивы непосредственно знаковыми ID:",
                  "нужны компактные взаимно однозначные mappings.",
                  "На 32 GiB RAM хранение ALS 32/64 выглядит реалистичным при компактных структурах и контроле RSS.",
                  "128 требует отдельной проверки пиков; обучение и его время не проверены. Начинать с 32 после baseline.",
                  "ALS следует оценивать как дополнительный источник кандидатов; необходим fallback для cold items.",
                  f"Неограниченное сочетание всех items пользователя дает примерно "
                  f"{interactions['unbounded_user_pair_expansions']:,.0f} неупорядоченных пар до агрегации.",
                  "Для co-visitation нужны временные окна, лимиты длины истории и top-K, без полного self-join.", "",
                  "## Группы и допустимые кандидаты", "",
                  f"В каталоге {summary['catalog']['microcategories']} микрокатегорий, "
                  f"{summary['catalog']['regions']} известных регионов, {summary['catalog']['locations']} локаций.",
                  f"Групп microcat-region {groups['count']:,}, включая группы с NULL region; "
                  f"размеры p25/p50/p75/p90/p95/p99: {groups['quantiles']}; max {groups['max']:,}.",
                  f"По распределению запросов размеры групп: {requests['group_size']['quantiles']}; "
                  f"среднее {requests['group_size']['mean']:.1f}.",
                  f"После исключения anchor и всех ранее написанных items: min {requests['eligible']['min']}, "
                  f"p50 {requests['eligible']['quantiles'][1]:,}, max {requests['eligible']['max']:,}.",
                  f"Доля <10: {100*requests['fraction_under_10_resolved']:.6f}% "
                  f"(точная доля {requests['fraction_under_10_resolved']:.10f}), пустых {pct(requests['fraction_zero_resolved'])}; "
                  f"неразрешенных по каталогу/региону: {requests['unresolved_candidate_counts']}.",
                  "Эти количества условны на трактовку catalog как активного снимка, которую предоставленный README явно не подтверждает.",
                  "Ни один пользовательский список кандидатов не материализуется; используются размеры групп и блокировки.",
                  f"При d=64 точный поиск требует в среднем {memory['exact_search_multiply_adds_per_request']['64']:,.0f} "
                  "multiply-add на запрос без учета фильтров и top-K. Это оценка операций, не latency benchmark.",
                  "Начать с точного блочного поиска по небольшим группам; для хвоста до 687 тыс. items сравнить",
                  "exact с отдельными индексами крупных групп, измеряя latency, память и Recall@100.",
                  "Глобальный ANN с последующей фильтрацией может терять полноту внутри редких групп.",
                  "При item-to-item можно кешировать соседей частых anchors. Не вычислять полную item-item матрицу.", "",
                  "## Ограничения и следующие решения", "",
                  f"Несогласованность history с catalog на {summary['metadata_mismatches']['joined_events']:,} совпавших событиях:",
                  f"microcat {summary['metadata_mismatches']['microcategory']:,}, region "
                  f"{summary['metadata_mismatches']['region']:,} (включая NULL только с одной стороны: "
                  f"{summary['metadata_mismatches']['region_one_missing']:,}), location {summary['metadata_mismatches']['location']:,}.",
                  "Это может отражать изменение метаданных или особенности данных; причина не установлена.",
                  "Для текущей выдачи фильтры следует применять по текущему catalog; старые события нельзя считать его копией.",
                  "Открытые вопросы: активность catalog, точный cutoff, выбор anchor-запросов, NULL region, официальный оценщик.",
                  "Сначала согласовать эти вопросы и temporal validation, затем измерить popularity/history baseline.",
                  "После этого отдельно сравнивать CF, ограниченную co-visitation и ALS; ранкер и ANN добавлять по измерениям.",
                  "Тесты на синтетических данных проверяют загрузку, нарушения контракта, уникальные пары, разреженность,",
                  "покрытие каталога, исключение ранее написанных items и обработку неизвестного региона.", ""])
    return "\n".join(lines)
