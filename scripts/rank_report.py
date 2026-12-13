import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import duckdb

from scripts.rank_prepare import select_retrieval
from src.ranking_data import original_split, retrieval_protocol
from src.ranking_features import feature_columns, feature_schema
from src.retrieval_experiments import save_json


def validation_blends(work, root, training):
    output = root/"blend_segments.json"
    if output.is_file():
        return json.loads(output.read_text(encoding="utf-8"))
    from src.rank_learning import blend_positions, fit_blocks, ordered_lists
    from src.ranked_inference import load_selection, segment_truth
    from src.ranking_blocks import prepare_fit
    from src.ranking_data import open_ranking_slice
    from src.ranking_experiments import truth_for
    from src.ranking_metrics import evaluate_rankings

    final,booster,_,_ = load_selection(work)
    sample,_ = prepare_fit(work,"validation")
    valid = fit_blocks([sample],final["depth"],spill=root/"spill_report")
    columns = [list(feature_schema()).index(name) for name in final["features"]]
    scores = booster.predict(valid.x[:,columns],num_threads=final["parameters"]["n_jobs"])
    truth,_ = truth_for("validation")
    con,*_ = open_ranking_slice(work,"validation")
    with con:
        segments = segment_truth(con,truth)
    result = {}
    for alpha in training["candidate_depths"][str(final["depth"])]["variants"]:
        ranked = ordered_lists(valid,blend_positions(scores,valid,float(alpha)))
        result[alpha] = {name:evaluate_rankings(items,ranked,len(items))["positive"]["ndcg_at_10"]
                         for name,items in segments.items()}
    save_json(output,result)
    return result


def report(work: Path, destination: Path) -> None:
    manifest = json.loads((work/"training_manifest.json").read_text(encoding="utf-8"))
    root = Path(manifest["run"])
    result = json.loads(Path(manifest["summary"]).read_text(encoding="utf-8"))
    pointwise = root/"pointwise.json"
    if pointwise.is_file():
        result["experiments"]["pointwise"] = json.loads(pointwise.read_text(encoding="utf-8"))
    pilot = work/"pilot_model.json"
    if pilot.is_file():
        result["pilot_model"] = json.loads(pilot.read_text(encoding="utf-8"))
    result["evaluation"] = {
        split:json.loads((root/f"evaluation_{split}.json").read_text(encoding="utf-8"))
        for split in ("validation","local_test","submission")
    }
    result["blend_segments"] = validation_blends(work,root,result)
    val,test,submission = (result["evaluation"][name] for name in ("validation","local_test","submission"))
    final = result["selected"]
    baseline = json.loads(Path("reports/baseline_summary.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(Path("artifacts/baseline/answer.csv").read_bytes()).hexdigest()
    if sha != baseline["submission"]["sha256"]:
        raise ValueError("The baseline CSV changed")
    reference = baseline["validation"]["results"]["priority"]["positive"]["ndcg_at_10"]
    target_ndcg = val["positive"]["ndcg_at_10"]
    prior = result["heuristic"]["positive"]["ndcg_at_10"]
    tuning_score = (result["candidate_depths"][str(final["depth"])]["variants"][str(final["blend_model_weight"])]
                    ["positive"]["ndcg_at_10"] if final["use_model"] else prior)
    if abs(target_ndcg-tuning_score)>1e-10:
        raise ValueError(f"Full validation and fixed checkpoint differ: {target_ndcg} vs {tuning_score}")
    result["comparison"] = {"baseline_ndcg":reference,"heuristic_ndcg":prior,
                            "gain_vs_baseline":target_ndcg-reference,"gain_vs_heuristic":target_ndcg-prior,
                            "baseline_csv_sha256":sha}
    validation_db,*_ = original_split("validation")
    _,pool_files,_ = retrieval_protocol()
    with duckdb.connect(str(validation_db),read_only=True) as con:
        target_counts = con.execute("""
            SELECT count(*),count(*) FILTER(WHERE p.rank<=100),count(p.rank)
            FROM targets t LEFT JOIN read_parquet(?) p
              ON p.request_id=t.request_id AND p.candidate_item_id=t.item_id
            """,[[str(file) for file in pool_files]]).fetchone()
    result["validation_target_pairs"] = dict(zip(("total","found_at_100","found_at_300"),target_counts))
    schema = feature_schema()
    counts = dict(Counter(spec["group"] for spec in schema.values()))
    result["feature_counts"] = counts
    excluded = {"user_id","item_id","candidate_item_id","anchor_item_id","request_id","split","cutoff_us","label"}
    if excluded & set(final["features"]):
        raise ValueError("A label, identifier or absolute cutoff entered the model")
    checked = {}
    definitions = feature_columns(0)
    for name,gain in result["gain_importance"][:12]:
        if gain>0:
            group, _, expression = definitions[name]
            if any(word in expression.lower().split() for word in ("label","target","targets")):
                raise ValueError(f"Forbidden reference in model feature {name}")
            checked[name] = {"group":group,"expression":expression}
    result["feature_audit"] = {
        "group_keys_excluded":True,"cutoff_excluded":True,"target_excluded":True,
        "final_validation_matches_checkpoint":True,
        "top_gain_features":checked,
    }
    destination.mkdir(parents=True,exist_ok=True)

    def n(value):
        return f"{value:,}".replace(","," ")

    def row_metrics(metrics):
        return " | ".join(f"{metrics[group][key]:.6f}" for group,key in (
            ("all","ndcg_at_10"),("positive","ndcg_at_10"),
            ("positive","hit_rate_at_10"),("positive","recall_at_10")))

    lines = [
        "# Supervised learning-to-rank", "",
        f"Validation NDCG@10 по запросам с таргетами выросла с {prior:.6f} до {target_ndcg:.6f}. "
        f"Предыдущий baseline имел {reference:.6f}. "
        f"Выбран вариант {final['winner']} с depth {final['depth']} и весом модели {final['blend_model_weight']}.", "",
        "## Срезы и признаки", "",
        "Train использует cutoff -96 и -72 часа. Сначала строятся retrieval-индексы на всех исходных запросах "
        "и предшествующей истории. В обучающем Parquet сохраняются группы с найденными позитивами и негативами. "
        "Таргеты не добавляются в пул. Validation использует прежние 50 000 запросов. "
        "При поиске checkpoint оцениваются строки запросов с таргетами и полный знаменатель метрик. "
        "Замороженная модель затем предсказывает по всем запросам validation. Local test открыт после выбора параметров.", "",
        "Таргеты каждого запроса - уникальные объявления с first_text_message пользователя в [T,T+24h), "
        "после проверки каталога, microcat-region, исключения anchor и контактов до T. "
        "Retrieval использует события до T для построения scores и рангов. Таргеты нужны ему только для оценки. "
        "У ранкера label=1 означает, что кандидат входит в это множество, label=0 означает отсутствие наблюдаемого "
        "позитива в окне. Отсутствующие в пуле таргеты остаются в знаменателе оценки.", "",
        "| Срез | Cutoff (ч от нуля) | Строки fit-блока | Группы с кандидатами | Позитивные кандидаты | Полные таргеты |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for role, stats in result["split_stats"].items():
        lines.append(f"| {role} | {stats['cutoff_us']//3600000000} | {n(stats['rows'])} | {n(stats['groups'])} | "
                     f"{n(stats['positive_candidates'])} | {n(stats['target_pairs'])} |")
    public_stats = list((work/"submission").glob("*/prepare_resources.json"))
    if len(public_stats)==1:
        result["public_preparation"] = json.loads(public_stats[0].read_text(encoding="utf-8"))
    pilots = [row for file in (work/"validation").glob("*/fit_*.json")
              if (row:=json.loads(file.read_text(encoding="utf-8")))["groups"]<=20]
    if pilots:
        result["feature_pilot"] = pilots[0]
    lines += [
        "", f"Всего {len(schema)} признака, выбранная модель принимает {len(final['features'])}. "
        "Группы и объемы: " + ", ".join(f"{key} {count}" for key,count in counts.items()) + ".", "",
        "Item conversion сглаживается на единой когорте уникальных исторических покупателей объявления. "
        "Числитель учитывает покупателей, написавших продавцу. Знаменатель учитывает покупателей с любым событием. "
        "Используется prior 2/40. Признаки после anchor view учитывают события строго до общего cutoff. "
        "У холодных items счетчики равны нулю, ненаблюдаемые даты и scores остаются NULL. "
        "В модели отсутствуют идентификаторы, split, абсолютный cutoff и признаки таргета.", "",
        "## Oracle", "",
        "Oracle ставит найденные в префиксе позитивы первыми. IDCG использует весь допустимый truth.",
        f"В validation найдено {n(target_counts[1])} из {n(target_counts[0])} пар запрос-таргет в top-100 "
        f"и {n(target_counts[2])} в top-300. Macro Recall сначала делит найденные на все таргеты "
        "отдельно для каждого позитивного запроса и затем усредняет эти доли.",
        "", "| Глубина | Oracle все | Oracle позитивные | Эвристика позитивные | Разрыв | Ничего не найдено | Oracle=1 (позитивные) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for depth,row in result["oracle"].items():
        lines.append(f"| {depth} | {row['all']:.6f} | {row['positive']:.6f} | {row['heuristic_positive']:.6f} | "
                     f"{row['gap_positive']:.6f} | {row['miss_positive_fraction']:.2%} | {row['perfect_positive_fraction']:.2%} |")
    lines += [
        "", "## Сравнение моделей", "",
        "HitRate, Recall@10, candidate recall и Oracle в таблице относятся к запросам с таргетами. "
        "Время inference измерено на позитивных validation-группах при подборе. "
        "Пиковый RSS по эксперименту включает модель и загруженные матрицы.", "",
        "| Модель | NDCG все | NDCG позитивные | HR@10 | R@10 | Candidate R@100 | Candidate R@300 | Oracle@10 | Iteration | Train, с | Predict, с | RSS, GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    heuristic = result["heuristic"]
    lines.append(f"| Эвристика | {row_metrics(heuristic)} | {heuristic['candidate_recall_at_100']:.6f} | "
                 f"{heuristic['candidate_recall_at_300']:.6f} | {heuristic['oracle']['positive']:.6f} | - | - | - | - |")
    for name,row in result["experiments"].items():
        m = row["metrics"]
        lines.append(f"| {name} | {row_metrics(m)} | {m['candidate_recall_at_100']:.6f} | "
                     f"{m['candidate_recall_at_300']:.6f} | {m['oracle']['positive']:.6f} | {row['best_iteration']} | "
                     f"{row['training_seconds']:.2f} | {row['inference_seconds']:.2f} | {row['peak_rss_bytes']/2**30:.2f} |")
    lines += [
        "", f"Параметры выбранного checkpoint: {final['best_iteration']} деревьев, "
        f"num_leaves={final['parameters']['num_leaves']}, reg_lambda={final['parameters']['reg_lambda']}, "
        f"learning_rate={final['parameters']['learning_rate']}, min_child_samples={final['parameters']['min_child_samples']}.",
        "Сетка ограничена одним вариантом с 15 листьями и большей регуляризацией после ablation. "
        "Pointwise использует те же группы и фиксированное число деревьев из выбранного LambdaRank. "
        "Этот контроль не участвует в выборе LambdaRank.", "",
        "| Глубина пула | NDCG модели | NDCG при весе 0.9 | NDCG при весе 0.75 |",
        "|---|---:|---:|---:|",
    ]
    for depth, item in result["candidate_depths"].items():
        values = [item["variants"][alpha]["positive"]["ndcg_at_10"] for alpha in ("1.0","0.9","0.75")]
        lines.append(f"| {depth} | " + " | ".join(f"{v:.6f}" for v in values)+" |")
    lines += [
        "", "## Финальная оценка и диагностика", "",
        "| Срез | NDCG все | NDCG позитивные | HR@10 | R@10 | Оценено кандидатов |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Validation | {row_metrics(val)} | {n(val['scored_rows'])} |",
        f"| Local test | {row_metrics(test)} | {n(test['scored_rows'])} |",
        "", "Local test уже использовался при проверке прежнего baseline. "
        "Оценка относится к заранее зафиксированному ранкеру.", "",
        "| Сегмент validation | Запросы | Эвристика NDCG@10 | Ранкер NDCG@10 |",
        "|---|---:|---:|---:|",
    ]
    for name, row in val["segments"].items():
        h,m = (row[key]["positive"]["ndcg_at_10"] for key in ("heuristic","ranked"))
        lines.append(f"| {name} | {row['ranked']['requests']} | {h:.6f} | {m:.6f} |" if h is not None
                     else f"| {name} | 0 | - | - |")
    diag = result["blend_segments"]
    if all(key in diag for key in ("0.75","1.0")):
        lines += [
            "", f"Вес модели 0.75 повышает NDCG ранее просмотренных объявлений с "
            f"{diag['1.0']['viewed']:.6f} до {diag['0.75']['viewed']:.6f} по сравнению с чистым ранкером "
            f"и снижает NDCG новых для пользователя объявлений с {diag['1.0']['new_other']:.6f} "
            f"до {diag['0.75']['new_other']:.6f}. Чистый ранкер выбран по общей validation NDCG@10.",
        ]
    lines += ["", "| Признак | Gain |", "|---|---:|"]
    for key,gain in result["gain_importance"][:12]:
        lines.append(f"| {key} | {gain:.1f} |")
    lines += [
        "", "Контроль утечек проверяет вычисление временных признаков на истории до cutoff, "
        "схему модели и независимые ключи групп. Синтетический тест добавляет события на cutoff и после него. "
        "Исторические ranks и scores получены до присоединения таргетов.", "",
        "## Ресурсы и submission", "",
    ]
    train_seconds = result["training_wall_seconds"]
    lines.append(f"Сравнение LambdaRank с готовыми матрицами и выбор глубины заняли {train_seconds:.1f} с.")
    if "feature_pilot" in result:
        p = result["feature_pilot"]
        lines.append(f"Пилот подготовил {n(p['rows'])} строк за {p['wall_seconds']:.1f} с, "
                     f"включая {p['resources']['aggregates']['seconds']:.1f} с на общие агрегаты.")
    if "public_preparation" in result:
        stages = result["public_preparation"].values()
        lines.append(f"Публичные индексы и агрегаты строились отдельно за {sum(r['seconds'] for r in stages):.1f} с. "
                     f"Пиковый RSS этих стадий составил {max(r['peak_rss_bytes'] for r in stages)/2**30:.2f} GiB.")
    lines.append("")
    for split,row in result["evaluation"].items():
        rss = max(res["peak_rss_bytes"] for res in row["resources"].values())
        lines.append(f"- {split}: {row['wall_seconds']:.1f} с полного запуска, "
                     f"{row['inference_seconds']:.1f} с в LightGBM predict, пик {rss/2**30:.2f} GiB.")
    lines += [
        "", f"Файл `{submission['path']}` содержит {n(submission['requests'])} запросов, "
        f"{n(submission['recommendations'])} рекомендаций, длины {submission['min_length']}-{submission['max_length']}. "
        f"Размер {n(submission['file_bytes'])} байт, UTF-8. "
        "Проверены допустимость, уникальность и полное соответствие запросам. Повторный скоринг, "
        "сортировка и сериализация на тех же блоках признаков дали одинаковые SHA-256. "
        "Контрольная сумма baseline сохранилась.", "",
        "Следующий эксперимент с ALS имеет смысл отдельно оценить на новых для пользователя объявлениях "
        "с историей. Сравнение проводится по приросту candidate recall и Oracle. Латентные факторы следует "
        "строить для каждого cutoff отдельно. Точный поиск внутри групп служит контрольным вариантом "
        "для ANN на крупных группах.", "",
    ]
    (destination/"ranking_report.md").write_text("\n".join(lines),encoding="utf-8")
    save_json(destination/"ranking_summary.json",result)


def main():
    parser = argparse.ArgumentParser(description="Publish aggregate ranking metrics to local report files")
    parser.add_argument("--work-dir",type=Path,default=Path("artifacts/ranking"))
    parser.add_argument("--reports-dir",type=Path,default=Path("reports"))
    parser.add_argument("--retrieval-manifest",type=Path,default=Path("artifacts/retrieval/summary.json"))
    args = parser.parse_args()
    select_retrieval(args)
    report(args.work_dir,args.reports_dir)


if __name__ == "__main__":
    main()
