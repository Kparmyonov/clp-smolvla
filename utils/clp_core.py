"""Ядро CLP: оценка слоёв по CKA и выбор слоёв для удаления. Не зависит от модели.

По статье arXiv:2606.20246. reps[0] — вход слоя 0, reps[i + 1] — выход слоя i.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import torch

# --------------------------------------------------------------------------------------
# 1. Как сравнить два слоя
# --------------------------------------------------------------------------------------


def _center(x: torch.Tensor) -> torch.Tensor:
    """Вычитает среднее по токенам."""
    return x - x.mean(dim=0, keepdim=True)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Линейная CKA между X [n, p] и Y [n, q]: 1 — одинаковая геометрия, 0 — никакой связи."""
    x = _center(x.double())
    y = _center(y.double())
    if x.shape[0] <= max(x.shape[1], y.shape[1]):
        k, l = x @ x.T, y @ y.T
        hsic_xy, hsic_xx, hsic_yy = (k * l).sum(), (k * k).sum(), (l * l).sum()
    else:
        hsic_xy = (y.T @ x).pow(2).sum()
        hsic_xx = (x.T @ x).pow(2).sum()
        hsic_yy = (y.T @ y).pow(2).sum()
    denom = torch.sqrt(hsic_xx * hsic_yy)
    return float(hsic_xy / denom) if denom > 0 else float("nan")


def _gram_cka_matrix(reps: Sequence[torch.Tensor]) -> torch.Tensor:
    """CKA между всеми парами слоёв для одного примера, матрица [L+1, L+1]."""
    grams = []
    for x in reps:
        xc = _center(x.double())
        grams.append((xc @ xc.T).flatten())
    g = torch.stack(grams)  # [L+1, n*n]
    hsic = g @ g.T
    d = torch.sqrt(torch.diag(hsic))
    return hsic / torch.outer(d, d).clamp_min(1e-30)


def _cosine_matrix(reps: Sequence[torch.Tensor]) -> torch.Tensor:
    """Средний косинус между слоями для одного и того же токена."""
    z = torch.stack([torch.nn.functional.normalize(x.double(), dim=-1) for x in reps])  # [L+1, n, d]
    return torch.einsum("lnd,mnd->lmn", z, z).mean(-1)


def _neg_nmse_matrix(reps: Sequence[torch.Tensor]) -> torch.Tensor:
    """Минус нормированный MSE между слоями: ближе к 0 — слои похожее."""
    x = torch.stack([r.double() for r in reps])  # [L+1, n, d]
    sq = x.pow(2).sum(-1).mean(-1)  # [L+1]
    flat = x.flatten(1)  # [L+1, n*d]
    diff = torch.cdist(flat, flat).pow(2) / x.shape[1]  # средний по токенам квадрат разницы между слоями
    scale = 0.5 * (sq[:, None] + sq[None, :])
    return -(diff / scale.clamp_min(1e-30))


METRICS: dict[str, Callable[[Sequence[torch.Tensor]], torch.Tensor]] = {
    "cka": _gram_cka_matrix,
    "cosine": _cosine_matrix,
    "neg_nmse": _neg_nmse_matrix,
}


# --------------------------------------------------------------------------------------
# 2. Копим сходство слоёв по калибровочным батчам
# --------------------------------------------------------------------------------------


@dataclass
class SimilarityAccumulator:
    """Усредняет матрицы сходства слоёв по калибровочным примерам.

    per_sample — CKA по каждому примеру отдельно (как в коде авторов); concat — по всем токенам сразу.
    """

    metrics: tuple[str, ...] = ("cka", "cosine", "neg_nmse")
    mode: str = "per_sample"
    max_concat_tokens: int = 4096
    max_tokens_per_sample: int | None = None
    seed: int = 0
    _sums: dict = field(default_factory=dict, init=False)
    _count: int = field(default=0, init=False)
    _concat: list = field(default_factory=list, init=False)
    _gen: torch.Generator = field(init=False)

    def __post_init__(self):
        assert self.mode in ("per_sample", "concat")
        self._gen = torch.Generator().manual_seed(self.seed)

    @torch.no_grad()
    def update(self, reps: Sequence[torch.Tensor], valid: torch.Tensor | None = None) -> None:
        """Добавляет батч: reps — L+1 тензоров [B, T, D], valid — маска настоящих токенов."""
        bsz, tlen = reps[0].shape[:2]
        if valid is None:
            valid = torch.ones(bsz, tlen, dtype=torch.bool)
        valid = valid.cpu()
        for b in range(bsz):
            idx = valid[b].nonzero().squeeze(-1)
            if self.max_tokens_per_sample and idx.numel() > self.max_tokens_per_sample:
                perm = torch.randperm(idx.numel(), generator=self._gen)[: self.max_tokens_per_sample]
                idx = idx[perm.sort().values]
            sample = [r[b].detach().float().cpu()[idx] for r in reps]
            if self.mode == "per_sample":
                for m in self.metrics:
                    mat = METRICS[m](sample)
                    self._sums[m] = self._sums.get(m, 0) + mat
                self._count += 1
            else:
                self._concat.append(sample)

    def result(self) -> dict[str, torch.Tensor]:
        if self.mode == "per_sample":
            assert self._count > 0, "нет данных: update() ни разу не вызывался"
            return {m: (s / self._count).float() for m, s in self._sums.items()}
        n_layers = len(self._concat[0])
        stacked = [torch.cat([s[l] for s in self._concat]) for l in range(n_layers)]
        n = stacked[0].shape[0]
        if n > self.max_concat_tokens:
            idx = torch.randperm(n, generator=self._gen)[: self.max_concat_tokens]
            stacked = [x[idx] for x in stacked]
        out = {}
        for m in self.metrics:
            if m == "cka":  # если токенов много, считаем другим способом, без большой матрицы n×n
                mat = torch.zeros(n_layers, n_layers)
                for i in range(n_layers):
                    for j in range(i, n_layers):
                        mat[i, j] = mat[j, i] = linear_cka(stacked[i], stacked[j])
                out[m] = mat
            else:
                out[m] = METRICS[m](stacked).float()
        return out


# --------------------------------------------------------------------------------------
# 3. Какие слои удалить (Algorithm 1 из статьи)
# --------------------------------------------------------------------------------------


def adjacent_scores(sim: torch.Tensor) -> torch.Tensor:
    """Балл слоя i: сходство его входа и выхода. Чем выше, тем меньше слой что-то меняет."""
    return torch.diagonal(sim, offset=1).clone()


def redundant_blocks(scores: torch.Tensor, tau: float) -> list[dict]:
    """Группы подряд идущих слоёв с баллом не ниже порога τ."""
    blocks, cur = [], []
    for i, s in enumerate(scores.tolist()):
        if s >= tau and i > 0:
            cur.append(i)
        elif cur:
            blocks.append({"anchor": cur[0] - 1, "removable": cur})
            cur = []
    if cur:
        blocks.append({"anchor": cur[0] - 1, "removable": cur})
    return blocks


def select_layers_to_remove(
    scores: torch.Tensor,
    k: int | None = None,
    tau: float | None = None,
    protected: Iterable[int] = (0,),
    is_valid: Callable[[tuple[int, ...]], bool] | None = None,
    max_exhaustive: int = 3_000_000,
) -> list[int]:
    """Выбирает k слоёв с наибольшим баллом; если задано ограничение is_valid — лучший допустимый набор."""
    protected = set(protected)
    cand = [i for i in range(len(scores)) if i not in protected]
    if tau is not None and k is None:
        cand = [i for i in cand if scores[i] >= tau]
        k = len(cand)
    assert k is not None and 0 <= k <= len(cand), f"k={k}, кандидатов {len(cand)}"
    if is_valid is None:
        order = sorted(cand, key=lambda i: float(scores[i]), reverse=True)
        return sorted(order[:k])
    n_comb = math.comb(len(cand), k)
    if n_comb > max_exhaustive:
        raise ValueError(f"слишком много комбинаций ({n_comb}); уменьшите k или задайте эвристику")
    best, best_val = None, -math.inf
    for comb in itertools.combinations(cand, k):
        if not is_valid(comb):
            continue
        val = float(sum(scores[i] for i in comb))
        if val > best_val:
            best, best_val = comb, val
    if best is None:
        raise ValueError("нет допустимого набора слоёв при данном k и ограничениях")
    return sorted(best)


def interleave_constraint(n_layers: int, every_n: int) -> Callable[[tuple[int, ...]], bool]:
    """Проверка, что после удаления слои по-прежнему чередуются (в SmolVLA: self- и cross-attention).

    Для чередования через один это значит: удалять слои только парами подряд.
    """

    def kind(i: int) -> bool:
        return every_n > 0 and i % every_n == 0

    def is_valid(removed: tuple[int, ...]) -> bool:
        kept = [i for i in range(n_layers) if i not in set(removed)]
        return all(kind(old) == kind(new) for new, old in enumerate(kept))

    return is_valid


def baseline_selection(name: str, n_layers: int, k: int, protected=(0,), seed: int = 0,
                       is_valid=None) -> list[int]:
    """Контрольные варианты: случайные k слоёв или последние k слоёв."""
    cand = [i for i in range(n_layers) if i not in set(protected)]
    if name == "last_k":
        removed = cand[-k:] if k else []
        if is_valid is None or is_valid(tuple(removed)):
            return sorted(removed)
        raise ValueError("last_k нарушает ограничение")
    if name == "random":
        g = torch.Generator().manual_seed(seed)
        for _ in range(10_000):
            perm = torch.randperm(len(cand), generator=g)[:k].tolist()
            removed = tuple(sorted(cand[p] for p in perm))
            if is_valid is None or is_valid(removed):
                return list(removed)
        raise ValueError("не нашли допустимый случайный набор")
    raise ValueError(name)


# --------------------------------------------------------------------------------------
# 4. Вспомогательные функции
# --------------------------------------------------------------------------------------


def kept_from_removed(n_layers: int, removed: Iterable[int]) -> list[int]:
    removed = set(removed)
    return [i for i in range(n_layers) if i not in removed]


def remap_layer_keys(state_dict: dict, prefix: str, kept: Sequence[int]) -> dict:
    """Перенумеровывает слои в весах модели и выбрасывает удалённые."""
    old2new = {old: new for new, old in enumerate(kept)}
    out = {}
    for key, val in state_dict.items():
        if key.startswith(prefix):
            rest = key[len(prefix):]
            num, _, tail = rest.partition(".")
            if num.isdigit():
                if int(num) not in old2new:
                    continue
                key = f"{prefix}{old2new[int(num)]}.{tail}"
        out[key] = val
    return out


def count_params(module: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def benchmark(fn: Callable[[], object], n_warmup: int = 3, n_iter: int = 20) -> dict:
    """Время вызова fn() в мс: медиана и разброс."""
    import time

    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    for _ in range(n_warmup):
        fn()
    sync()
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
    t = torch.tensor(times)
    return {"median_ms": float(t.median()), "p10_ms": float(t.quantile(0.1)), "p90_ms": float(t.quantile(0.9))}


def plot_similarity(mats: dict[str, torch.Tensor], title: str = "", removed: Sequence[int] = (),
                    path: str | None = None):
    """Рисует сходство слоёв и баллы, отмечая удаляемые слои."""
    import matplotlib.pyplot as plt

    names = list(mats)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4.2 * (len(names) + 1), 3.8))
    for ax, name in zip(axes, names):
        m = mats[name].numpy()
        vmin, vmax = (0, 1) if name in ("cka", "cosine") else (m.min(), 0)
        im = ax.imshow(m, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(f"{title} {name}\n(0 = эмбеддинги, i+1 = выход слоя i)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax = axes[-1]
    s = adjacent_scores(mats["cka"]).numpy()
    colors = ["tab:red" if i in set(removed) else "tab:blue" for i in range(len(s))]
    ax.bar(range(len(s)), s, color=colors)
    ax.set_ylim(min(0.5, s.min() - 0.05), 1.0)
    ax.set_xlabel("слой i")
    ax.set_title("s_i = CKA(вход_i, выход_i); красные — удаляем", fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
