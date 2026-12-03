# Логи (Ivanov)

Журналы запусков для `CLP_SmolVLA.ipynb`: пилот, baseline, CLP и случайный контроль (26–27 ноября), затем повторные оценки baseline и random с seed оценки 1 и 2 (29 ноября). Файлы пронумерованы в порядке запуска. Большие журналы сжаты gzip: `zcat имя.log.gz | less`.

Повторные оценки clp с seed оценки 1 и 2 запускались в очереди второй части, поэтому лежат в `Parmyonov/logs/` (`07_clp_eval_seed1.log.gz`, `09_clp_eval_seed2.log.gz`), там же повторное обучение clp-seed1.

Внутри журналов модели названы так, как на сервере: `baseline-seed0` = baseline, `paired-clp` = clp, `random-control` = random, `v6-hybrid` / `v6-skip8` / `v6-skip7` = hybrid / skip8 / skip7. Ноутбук ссылается на серверные пути; они приведены в последнем столбце.

| Файл | Что внутри | Путь на сервере |
|---|---|---|
| `01_pilot_train.log` | Пилотное обучение: проверка окружения и скорости | `pilot/train.log` |
| `02_clp_queue.log` | Журнал очереди этапа CLP | `overnight/queue.log` |
| `03_baseline_train.log.gz` | Обучение baseline | `baseline-seed0/train.log` |
| `04_baseline_check_9000.log.gz` | Проверка baseline на 80 эпизодах после 9 000 обновлений | `baseline-seed0/gate-9000.log` |
| `05_baseline_check_12000.log.gz` | Проверка baseline на 80 эпизодах после 12 000 обновлений | `baseline-seed0/gate-12000.log` |
| `06_baseline_train_to_15000.log.gz` | Дообучение baseline до 15 000 обновлений | `baseline-seed0/resume.log` |
| `07_baseline_eval_seed0.log.gz` | Оценка baseline, 400 эпизодов, seed оценки 0 | `baseline-seed0/eval-400.log` |
| `08_clp_pruning.log` | Калибровка CLP и проверка обрезанных моделей clp и random | `overnight/pruning.log` |
| `09_clp_train.log.gz` | Обучение clp | `paired-clp/train.log` |
| `10_clp_eval_seed0.log.gz` | Оценка clp, seed оценки 0 | `paired-clp/eval-400.log` |
| `11_random_train.log.gz` | Обучение random | `random-control/train.log` |
| `12_random_eval_seed0.log.gz` | Оценка random, seed оценки 0 | `random-control/eval-400.log` |
| `13_eval_seeds_environment.txt` | Версии пакетов и GPU для повторных оценок | `environment-day4.txt` |
| `14_eval_seeds_queue.log` | Журнал повторных оценок baseline и random | `day4/queue.log` |
| `15_baseline_eval_seed1.log.gz` | Оценка baseline, seed оценки 1 | `baseline-seed0/eval-400-seed1.log` |
| `16_baseline_eval_seed2.log.gz` | Оценка baseline, seed оценки 2 | `baseline-seed0/eval-400-seed2.log` |
| `17_random_eval_seed1.log.gz` | Оценка random, seed оценки 1 | `random-control/eval-400-seed1.log` |
| `18_random_eval_seed2.log.gz` | Оценка random, seed оценки 2 | `random-control/eval-400-seed2.log` |
