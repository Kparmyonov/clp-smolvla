"""Общие функции анализа для обоих ноутбуков: таблицы, статистика и графики по results.json."""
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

# Все результаты эксперимента: успех каждого эпизода, кривые обучения, удалённые слои,
# баллы CKA и замеры скорости.
R = json.loads((Path(__file__).parent / "results.json").read_text())
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
FIG = Path("figures")  # графики кладём рядом с ноутбуком, который их рисует


def evals(model, seeds=(0, 1, 2)):
    """Успех каждого эпизода модели: 1 или 0."""
    out = {}
    for seed, suites in R["models"][model]["eval"].items():
        if int(seed) not in seeds:
            continue
        for suite, tasks in suites.items():
            for task, successes in tasks.items():
                for j, s in enumerate(successes):
                    out[suite, int(task), int(seed), j] = s
    return out


def wilson(k, n):
    """95% интервал для доли успехов k из n, в процентах."""
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    c, d = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return 100 * (c - d) / (1 + z * z / n), 100 * (c + d) / (1 + z * z / n)


def paired(reference, candidate, seeds=(0, 1, 2)):
    """Насколько candidate лучше reference на одних и тех же эпизодах, в п.п.

    Возвращает разность, 95% интервал (бутстрэп по задачам) и одностороннюю нижнюю границу.
    """
    a, b = evals(reference, seeds), evals(candidate, seeds)
    assert a.keys() == b.keys()  # у обеих моделей должны быть одни и те же эпизоды
    diffs = []
    for task in sorted({k[:2] for k in a}):
        rows = [k for k in a if k[:2] == task]
        diffs.append((sum(b[k] > a[k] for k in rows) - sum(a[k] > b[k] for k in rows)) / len(rows))
    sample = np.random.default_rng(41).choice(diffs, (10000, len(diffs)), replace=True).mean(axis=1) * 100
    lo, hi = np.percentile(sample, [2.5, 97.5])
    return 100 * np.mean(diffs), lo, hi, np.percentile(sample, 5)


def save(fig, name):
    """Сохраняет график в figures/ и показывает его."""
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=140, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(FIG / name)))


def plot_curves(models, name):
    """Кривые обучения: лосс и ошибка на отложенных эпизодах."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for m in models:
        steps, loss = np.array(R["models"][m]["train_loss"]).T  # лосс записан каждые 25 обновлений
        smooth = np.convolve(loss, np.ones(8) / 8, mode="valid")  # сглаживаем, чтобы убрать шум от батчей
        style = "--" if m.endswith("seed1") else "-"
        a.plot(steps[7:], smooth, style, lw=1.2, label=m)
        upd, mae = np.array(R["models"][m]["validation"]).T  # проверка каждые 1 000 обновлений
        b.plot(upd, mae, style, marker=".", lw=1.2, label=m)
    a.set(yscale="log", xlabel="Обновления оптимизатора", ylabel="Flow-matching loss (скользящее среднее)",
          title="Лосс обучения")
    b.set(xlabel="Обновления оптимизатора", ylabel="MAE нормализованных действий",
          title="Ошибка действий на 40 отложенных эпизодах")
    for ax in (a, b):
        ax.grid(alpha=.25)
    b.legend(fontsize=8)
    save(fig, name)


def plot_success(models, name):
    """Доля успехов с 95% интервалом, всего и по наборам задач."""
    fig, axes = plt.subplots(1, 5, figsize=(15, 0.55 * len(models) + 1.6), sharey=True, layout="constrained")
    for ax, group in zip(axes, ["Все"] + SUITES):
        for i, m in enumerate(models):
            vals = [v for k, v in evals(m).items() if group == "Все" or k[0] == group]
            k, n = sum(vals), len(vals)
            lo, hi = wilson(k, n)
            ax.errorbar(100 * k / n, i, xerr=[[100 * k / n - lo], [hi - 100 * k / n]], fmt="o", capsize=3, color="#345c91")
        ax.set_title(group)
        ax.grid(axis="x", alpha=.25)
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(models)), [f"{m} (n={len(evals(m))})" for m in models])
    fig.supxlabel("Успех, %; 95% интервал Уилсона")
    save(fig, name)
