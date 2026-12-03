"""Собирает utils/results.json из журналов и JSON-файлов в Ivanov/logs и Parmyonov/logs.

Запуск из любой папки: python utils/build_results.py
Кривые обучения берутся из журналов обучения (*.log.gz), всё остальное — из JSON-файлов, которые
скрипты эксперимента сохранили на сервере: успех каждого эпизода (eval_info.json от lerobot-eval),
кривые проверки (validation.json), удалённые слои и баллы CKA, пропущенные слои expert, замеры скорости.
"""
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IV, PA = ROOT / "Ivanov/logs", ROOT / "Parmyonov/logs"

# Для каждой модели: журналы обучения (по порядку), файл кривой проверки и оценки по seed оценки.
MODELS = {
    "baseline": (IV, ["03_baseline_train", "06_baseline_train_to_15000"], "03_baseline_validation",
                 {0: "07_baseline_eval_seed0", 1: "15_baseline_eval_seed1", 2: "16_baseline_eval_seed2"}),
    "clp": (IV, ["09_clp_train"], "09_clp_validation",
            {0: "10_clp_eval_seed0", 1: PA / "07_clp_eval_seed1", 2: PA / "09_clp_eval_seed2"}),
    "clp-seed1": (PA, ["11_clp-seed1_train"], "11_clp-seed1_validation", {0: "12_clp-seed1_eval_seed0"}),
    "random": (IV, ["11_random_train"], "11_random_validation",
               {0: "12_random_eval_seed0", 1: "17_random_eval_seed1", 2: "18_random_eval_seed2"}),
    "hybrid": (PA, ["03_hybrid_train"], "03_hybrid_validation",
               {0: "04_hybrid_eval_seed0", 1: "08_hybrid_eval_seed1", 2: "10_hybrid_eval_seed2"}),
    "hybrid-seed1": (PA, ["13_hybrid-seed1_train"], "13_hybrid-seed1_validation", {0: "14_hybrid-seed1_eval_seed0"}),
    "skip7": (PA, ["17_skip7_train"], "17_skip7_validation",
              {0: "18_skip7_eval_seed0", 1: "21_skip7_eval_seed1", 2: "22_skip7_eval_seed2"}),
    "skip7-seed1": (PA, ["19_skip7-seed1_train"], "19_skip7-seed1_validation", {0: "20_skip7-seed1_eval_seed0"}),
    "skip8": (PA, ["05_skip8_train"], "05_skip8_validation", {0: "06_skip8_eval_seed0"}),
}
# Удалённые слои и баллы CKA (clp, random) и пропущенные слои expert (hybrid, skip7, skip8).
PRUNING = {"clp": IV / "08_clp_pruning_clp.json", "random": IV / "08_clp_pruning_random.json"}
SKIPPED = {"hybrid": PA / "01_hybrid_skipped_layers.json", "skip8": PA / "01_skip8_skipped_layers.json",
           "skip7": PA / "15_skip7_skipped_layers.json"}
# На сервере модели назывались по-другому; в results.json используются короткие имена.
RENAME = {"baseline-seed0": "baseline", "paired-clp": "clp", "random-control": "random"}


def read(path):
    return json.loads(Path(path).read_text())


def short(name):
    """Серверное имя модели -> короткое: paired-clp -> clp, v6-skip7 -> skip7."""
    return RENAME.get(name, name.removeprefix("v6-"))


def train_loss(folder, logs):
    """Лосс обучения из журналов lerobot-train: [номер обновления, лосс] каждые 25 обновлений."""
    curve, offset = [], 0
    for name in logs:
        text = gzip.decompress((folder / f"{name}.log.gz").read_bytes()).decode(errors="replace")
        freq = int(re.search(r"'log_freq': (\d+)", text)[1])   # как часто lerobot пишет лосс, в шагах
        count = 0
        for line in text.splitlines():
            m = re.search(r"(\d+)/(\d+) \[.*?\bstep:\S+ .*? loss:([\d.eE+-]+)", line)
            if m:
                count += 1
                step = count * freq
                assert abs(int(m[1]) - step) <= 1
                curve.append([int((offset + step) / 8), float(m[3])])   # 8 шагов = одно обновление
        offset = curve[-1][0] * 8   # дообучение продолжает счёт с того места, где остановились
    assert curve[-1][0] == 15000 and len(curve) == 600
    return curve


def episodes(path):
    """Успех каждого эпизода из eval_info.json: набор -> номер задачи -> [0/1 по эпизодам]."""
    info, out = read(path), {}
    for task in info["per_task"]:
        out.setdefault(task["task_group"], {})[str(task["task_id"])] = [int(x) for x in task["metrics"]["successes"]]
    assert sum(sum(v) for s in out.values() for v in s.values()) == info["overall"]["n_success"]
    return out


def latency(path):
    """Замер скорости с короткими именами моделей."""
    d = read(path)
    out = {k: {short(m): v for m, v in d[k].items()} for k in ("median_ms", "samples_ms")}
    out.update({k: short(v) if isinstance(v, str) else v for k, v in d.items() if k not in out})
    return out


def rounded(x):
    if isinstance(x, float):
        return round(x, 5)
    if isinstance(x, list):
        return [rounded(i) for i in x]
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return x


def build():
    models = {}
    for name, (folder, logs, validation, evals) in MODELS.items():
        d = {"validation": [[r["updates"], r["held_out_action_mae"]] for r in read(folder / f"{validation}.json")],
             "train_loss": train_loss(folder, logs),
             # оценка лежит в папке модели, если не указан полный путь (оценки clp с seed 1 и 2 — во второй части)
             "eval": {str(s): episodes(f.with_suffix(".json") if isinstance(f, Path) else folder / f"{f}.json")
                      for s, f in evals.items()}}
        if name in PRUNING:
            info = read(PRUNING[name])
            d["removed"], d["cka_scores"] = info["removed"], info["scores_by_partition"]
        if name in SKIPPED:
            d["expert_skip"] = read(SKIPPED[name])
        models[name] = d
    return rounded({
        "note": "Сводка результатов эксперимента CLP на SmolVLA/LIBERO. models.<модель>.eval: "
                "seed оценки -> набор задач -> задача -> успех в 10 эпизодах.",
        "episodes": read(IV / "03_baseline_episodes.json"),
        "models": models,
        "gate": {"9000": episodes(IV / "04_baseline_check_9000.json"),
                 "12000": episodes(IV / "05_baseline_check_12000.json")},
        "latency_all": latency(PA / "01_expert_skip_latency.json"),
        "latency_skip7": latency(PA / "15_skip7_latency.json"),
    })


if __name__ == "__main__":
    out = ROOT / "utils/results.json"
    out.write_text(json.dumps(build(), ensure_ascii=False, separators=(",", ":")))
    print("записан", out)
