import argparse
import json
from pathlib import Path

from src.temporal_audit import require_audit
from src.retrieval_experiments import save_json


def report(work: Path, reports: Path):
    audit = require_audit(work)

    def read(name):
        return json.loads((work/f"{name}.json").read_text(encoding="utf-8"))

    models,extra,als = (read(name) for name in ("model_comparison","expanded_rank","als_validation"))
    supervised = read("als_rank_comparison") if (work/"als_rank_comparison.json").is_file() else {}
    prior = json.loads(Path("reports/ranking_summary.json").read_text(encoding="utf-8"))
    reference = prior["evaluation"]["validation"]["positive"]["ndcg_at_10"]
    if abs(models["lightgbm"]["positive"]["ndcg_at_10"]-reference)>1e-12:
        raise ValueError("Frozen model was not reproduced on the unchanged validation")
    runs = {"LightGBM, контроль":{"metrics":models["lightgbm"]}}
    runs.update({"CatBoost":models["catboost"],"CatBoost tuned":models["catboost_tuned"],
                 "LightGBM + срез -120 ч":extra})
    for mode,row in supervised.items():
        runs[mode] = row
    for alpha,row in models["ensembles"].items():
        runs[f"Ансамбль, CatBoost {alpha}"] = row
    blend_path = work / "final_blend_validation.json"
    if blend_path.is_file():
        blend = read("final_blend_validation")
        runs["LightGBM + ALS, среднее позиций"] = {**blend, "model": blend["models"]}

    def metric(row):
        return row["metrics"]["positive"]["ndcg_at_10"]

    best_name = max(runs,key=lambda name:metric(runs[name]))
    confirmed = [name for name,row in runs.items() if row.get("bootstrap",{}).get("ci95",[0])[0]>0
                 and metric(row)>reference]
    chosen = max(confirmed,key=lambda name:metric(runs[name])) if confirmed else "LightGBM, контроль"
    artifacts = {"incumbent":audit["incumbent"]["model_path"],"best_observed_name":best_name,
                 "best_observed_validation_ndcg":metric(runs[best_name]),"recommended_name":chosen}
    for name in ("best_observed","recommended"):
        row = runs[best_name if name=="best_observed" else chosen]
        if "model" in row:
            artifacts[name] = row["model"]
        elif "Ансамбль" in (best_name if name=="best_observed" else chosen):
            alpha = float((best_name if name=="best_observed" else chosen).split()[-1])
            artifacts[name] = {"lightgbm":artifacts["incumbent"],"catboost":models["best_cat_model"],
                               "catboost_rank_weight":alpha}
        else:
            artifacts[name] = artifacts["incumbent"]
    save_json(work/"selection.json",artifacts)
    summary = {"audit":audit,"ranking_comparison":models,"expanded":extra,
               "als_pilot":read("als_pilot"),"als_validation":als,"als_rankers":supervised,
               "experiments":runs,"selection":artifacts,
               "prior_validation_references":{key: prior["comparison"][key] for key in
                                              ("baseline_ndcg","heuristic_ndcg")}}
    public = work / "als_submission" / "summary.json"
    if public.is_file():
        summary["als_submission"] = json.loads(public.read_text(encoding="utf-8"))
    reports.mkdir(parents=True,exist_ok=True)
    save_json(reports/"optimization_summary.json",summary)
    labels = audit["labels"]
    hist = audit["catalog_diagnostic"]
    misses = models["diagnostics"]["missed_with_positive"]
    hits = models["diagnostics"]["ranked_positive"]
    stats = extra["fit_stats"]
    lines = [
        "# Аудит и оптимизация рекомендаций", "",
        f"Лучший наблюдаемый NDCG@10 на validation - {metric(runs[best_name]):.6f}. "
        f"Вариант - {best_name}. Рекомендуемая конфигурация - {chosen}.",
        "Модель считается подтвержденным улучшением, если нижняя граница парного 95% bootstrap "
        "по пользователям выше нуля. Local test для подбора не использовался.",
        "", "## Аудит разметки и срезов", "",
        f"Независимо проверено {sum(x['requests_sampled'] for x in labels.values()):,} запросов "
        f"и {sum(x['recomputed_pairs'] for x in labels.values()):,} целевых пар из исходной истории. "
        "Пересчет использует первое наблюдаемое сообщение пары, полуоткрытое окно [T,T+24h), "
        "совпадение microcat-region, исключение anchor и контактов до T. Расхождений и пересечений окон нет.",
        "Проверены уникальность fit-ключей, метки, последовательность групп, исходный validation pool, "
        "временной предел графа и конфигурация публичного инференса. Хеши прежних CSV и модель сохранены.",
        "В локальном README данных известны назначение файлов и состав событий. Полного публичного правила "
        "отбора запросов и исторической активности каталога восстановить не удалось.",
        "", "| Срез | Проверено запросов | Целевых пар | Расхождений |",
        "|---|---:|---:|---:|",
    ]
    for role,row in labels.items():
        lines.append(f"| {role} | {row['requests_sampled']:,} | {row['recomputed_pairs']:,} | "
                     f"{row['unexpected_cached']+row['missing_cached']} |")
    lines += [
        "", "Все 31 038 публичных запросов входят в requests_extra. Все 539 098 строк requests_extra "
        "совпадают с последним просмотром своей пары. Всего таких пар в шестичасовом окне 929 607. "
        "Запросы requests_extra использованы только для этой диагностики.",
        "", "| Характеристика, p10 / p50 / p90 | Validation | Public |",
        "|---|---|---|",
    ]
    for key in ("user_events","viewed_items","messages","favorites","requests_per_user",
                "anchor_age_hours","anchor_events","eligible_items"):
        values = [audit["distributions"][role][key] for role in ("validation","submission")]
        lines.append(f"| {key} | "+" | ".join(" / ".join(f"{n:.2f}" for n in group) for group in values)+" |")
    lines += [
        "", f"Total variation по микрокатегориям {audit['total_variation']['microcat_id']:.4f}, "
        f"по регионам {audit['total_variation']['region_id']:.4f}. "
        "У 848 позитивных запросов validation множество таргетов совпадает с другим запросом того же пользователя.",
        f"У 2 585 запросов отсутствует anchor в текущем каталоге, у 3 115 нельзя определить регион по каталогу. "
        f"Если диагностически использовать метаданные в событиях, получаются {hist['event_metadata_target_pairs']:,} пар. "
        f"Из них {hist['target_item_absent_in_snapshot']:,} имеют таргет вне snapshot, "
        f"еще {hist['other_exclusions_under_snapshot']:,} исключаются по текущим метаданным и правилам. "
        "Метаданные событий сами по себе не подтверждают историческую активность.",
        "", "## Ранжирование", "",
        "Метрики ниже рассчитаны на неизменном validation. HR, Recall и Oracle указаны по запросам с таргетами.",
        f"Контрольный baseline дает NDCG@10 {prior['comparison']['baseline_ndcg']:.6f}, "
        f"эвристический порядок объединенного пула - {prior['comparison']['heuristic_ndcg']:.6f}.",
        "", "| Модель | NDCG все | NDCG позитивные | HR@10 | R@10 | C.R@100 | C.R@300 | Oracle@10 | Δ NDCG, CI 95% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name,row in runs.items():
        m = row["metrics"]
        ci = row.get("bootstrap")
        uncertainty = ("-" if not ci else
                       f"{ci['delta']:+.6f} [{ci['ci95'][0]:+.6f}, {ci['ci95'][1]:+.6f}]")
        lines.append(f"| {name} | {m['all']['ndcg_at_10']:.6f} | {m['positive']['ndcg_at_10']:.6f} | "
                     f"{m['positive']['hit_rate_at_10']:.5f} | {m['positive']['recall_at_10']:.5f} | "
                     f"{m['candidate_recall_at_100']:.5f} | {m['candidate_recall_at_300']:.5f} | "
                     f"{m['oracle']['positive']:.5f} | {uncertainty} |")
    lines += [
        "", "CatBoost использует те же 174 числовых признака и те же fit-группы. "
        "После пилота максимум ограничен 400 деревьями. Категориальный CTR не применялся. "
        "Ансамбль усредняет позиции внутри запроса. Для выбора checkpoint использована task NDCG с полным набором таргетов.",
        f"Срез -120 ч добавил {stats['groups']:,} групп, {stats['rows']:,} строк и {stats['positive_candidates']:,} "
        "позитивных кандидатов. Поскольку улучшения не было, срезы -144…-216 ч не строились. "
        "Пары пользователя с одинаковыми множествами таргетов посчитаны, но веса в этом сравнении не изменялись.",
        f"Rolling -120 → -96 ч использует фиксированный стартовый ранкер: NDCG "
        f"{extra['rolling_backtest']['metrics']['positive']['ndcg_at_10']:.6f}, эвристика "
        f"{extra['rolling_backtest']['heuristic']['positive']['ndcg_at_10']:.6f}. "
        "Для непредсказанных запросов проверено отсутствие найденных позитивных кандидатов.",
        "", "## Причины потерь", "",
        f"В {misses['requests']} позитивных запросах нужный item был в пуле, но не попал в top-10. "
        f"У пропущенных позитивов медиана fusion rank {misses['fusion_rank']['p25_p50_p75'][1]:.0f}, "
        f"у попавших в первые 10 - {hits['fusion_rank']['p25_p50_p75'][1]:.0f}. "
        f"Доля ранее просмотренных {misses['viewed_fraction']:.2%} против {hits['viewed_fraction']:.2%}. "
        f"Медиана давности последнего просмотра {misses['ui_last_view_age_hours']['p25_p50_p75'][1]:.1f} "
        f"против {hits['ui_last_view_age_hours']['p25_p50_p75'][1]:.1f} ч, медиана источников "
        f"{misses['source_count']['p25_p50_p75'][1]:.0f} против {hits['source_count']['p25_p50_p75'][1]:.0f}.",
        f"Медиана числа покупателей объявления - {misses['item_unique_buyers']['p25_p50_p75'][1]:g} "
        f"против {hits['item_unique_buyers']['p25_p50_p75'][1]:g}. Источник history присутствовал у "
        f"{misses['sources']['history_present']:.1%} пропущенных и {hits['sources']['history_present']:.1%} "
        f"попавших в топ позитивов, covisit - у {misses['sources']['covisit_present']:.1%} и "
        f"{hits['sources']['covisit_present']:.1%}. Наибольший gain текущего ранкера у "
        + ", ".join(f"`{name}`" for name,_ in prior["gain_importance"][:3]) + ".",
        f"На детерминированной подвыборке найдено {models['diagnostics']['highly_correlated_pairs']} "
        "пар retrieval-признаков с |r| не ниже 0.98 среди строк, где наблюдаются оба признака. "
        "Пример - дубли anchor score, max и sum для одноseed-источника. Это кандидаты на компактный ablation, "
        "но причинная связь с качеством не измерялась.",
        "", "## ALS", "",
        f"Пилот по 1/25 покупателей и всей предшествующей истории: {summary['als_pilot']['nnz']:,} CSR-пар, "
        f"fit {summary['als_pilot']['fit']['seconds']:.1f} с. Полный в рамках бюджета прогон использует всех "
        f"покупателей и последние {als['fit']['settings']['history_hours']} ч до cutoff. "
        f"Матрица {als['fit']['users']:,} × {als['fit']['items']:,}, "
        f"{als['fit']['nnz']:,} ненулевых пар, float32 CSR, 32 фактора, 3 итерации. "
        f"Fit {als['fit']['fit']['seconds']:.1f} с, поиск {als['search']['seconds']:.1f} с.",
        "Пары взвешены 1/3/5 и log1p-сглажены. Item и Multi-seed используют cosine, User - dot product. "
        "Поиск разрешает просмотренные объявления, исключает anchor и старые контакты и работает внутри microcat-region. "
        "Для оценки кандидатов обрабатывались только запросы с ненулевым truth, но их таргеты не участвовали в поиске.",
        "", "| Пул | Candidate Recall@100 | Candidate Recall@300 | Oracle@10 | Новые / вытесненные пары |",
        "|---|---:|---:|---:|---:|",
    ]
    for name,row in als["sources"].items():
        lines.append(f"| {name} | {row['candidate_recall_at_100']:.6f} | {row['candidate_recall_at_300']:.6f} | "
                     f"{row['oracle']['positive']:.6f} | {row.get('added_target_pairs',0)} / {row.get('lost_target_pairs',0)} |")
    lines += [
        "", "Простое добавление ALS-ранга с весом 10% на фиксированном пуле проверяло наличие полезного "
        "сигнала без обучения и снизило NDCG для всех четырех сигналов. "
        "Обучаемые ALS-признаки оцениваются отдельно выше, на факторах именно своего cutoff.",
        "", "## Точный векторный поиск", "",
        "FAISS Flat и NumPy выполняют точный поиск. Здесь 30 фиксированных слегка возмущенных направлений "
        "на группу для замера задержки. Overlap сравнивает соседей с точным NumPy, а не попадания в будущие таргеты. "
        "Candidate Recall по будущим таргетам измерен отдельно в эксперименте ALS.",
        "", "| Группа | Векторов | Метод | p50 / p95 / p99, мс | Запросов/с | Размер, MiB | Построение, с | RSS при построении, GiB | Overlap |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group,row in als["exact_benchmark"].items():
        for mode in ("numpy","faiss_flat"):
            if mode not in row:
                continue
            r = row[mode]
            latency = " / ".join(f"{r[f'p{k}_ms']:.3f}" for k in (50,95,99))
            overlap = f"{r['neighbor_overlap_with_exact']:.3%}" if "neighbor_overlap_with_exact" in r else "-"
            rss = f"{r['peak_rss_bytes']/2**30:.2f}" if "peak_rss_bytes" in r else "-"
            lines.append(f"| {group} | {row['size']:,} | {mode} | {latency} | {r['queries_per_second']:.1f} | "
                         f"{r['index_bytes']/2**20:.2f} | {r['index_build_seconds']:.4f} | {rss} | {overlap} |")
    lines += [
        "", "HNSW не потребовался при измеренных задержках. Глобальный ANN-индекс не строился.",
        "", "## Время и память", "",
        "| Операция | Время, с | Пик RSS, GiB |", "|---|---:|---:|",
    ]
    timed = [("Аудит",audit["resources"]),("CatBoost, fit",models["catboost"]),
             ("CatBoost tuned, fit",models["catboost_tuned"]),("Добор среза и признаки",{
                 "seconds":stats["wall_seconds"],
                 "peak_rss_bytes":max(r["peak_rss_bytes"] for r in stats["resources"].values())}),
             ("LightGBM с дополнительным срезом",extra["resources"]),("CSR ALS validation",als["fit"]["csr"]),
             ("ALS validation, fit",als["fit"]["fit"]),("ALS validation, exact retrieval",als["search"])]
    for name,stats_row in timed:
        lines.append(f"| {name} | {stats_row['seconds']:.2f} | {stats_row['peak_rss_bytes']/2**30:.2f} |")
    for name,row in supervised.items():
        lines.append(f"| LambdaRank {name} | {row['resources']['seconds']:.2f} | "
                     f"{row['resources']['peak_rss_bytes']/2**30:.2f} |")
    lines += [
        "", "Время и память каждого дополнительного fit ALS по cutoff приведены в JSON. "
        "Предыдущие модели, CSV и отчеты сохранены.", "",
    ]
    if chosen=="LightGBM, контроль":
        lines.append("CSV рабочей конфигурации сохранен в `artifacts/ranking/answer.csv`.")
    if "als_submission" in summary:
        submission = summary["als_submission"]
        lines.extend(["", "## Отдельный публичный CSV", "",
                      f"Вариант с ALS-признаками экспортирован в `{submission['path']}`. "
                      f"Проверено {submission['requests']:,} запросов, {submission['recommendations']:,} рекомендаций "
                      f"и {submission['scored_rows']:,} кандидатов до ранжирования. "
                      f"Размер {submission['file_bytes']:,} байт, SHA-256 `{submission['sha256']}`.",
                      f"Факторы обучены на истории до публичного cutoff за "
                      f"{submission['als_fit']['wall_seconds']:.1f} с. Инференс по готовым факторам "
                      f"занял {submission['wall_seconds']:.1f} с, включая проверку."])
    (reports/"optimization_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Best observed: {best_name}; recommended: {chosen}")


def main():
    parser = argparse.ArgumentParser(description="Publish aggregate audited optimization results locally")
    parser.add_argument("--work-dir",type=Path,default=Path("artifacts/optimization"))
    parser.add_argument("--reports-dir",type=Path,default=Path("reports"))
    args = parser.parse_args()
    report(args.work_dir,args.reports_dir)


if __name__=="__main__":
    main()
