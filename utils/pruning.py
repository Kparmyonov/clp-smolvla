import json
from pathlib import Path

import torch
from torch import nn

import clp_core


class SmolVLAHiddenRecorder:
    """Записывает скрытые состояния на входе каждого слоя VLM и action expert SmolVLA.

    Хуки стоят на layernorm-ах, потому что SmolVLA не вызывает слои целиком.
    """

    def __init__(self, policy):
        self.vwe = policy.model.vlm_with_expert
        self.models = {"vlm": self.vwe.get_vlm_model().text_model, "expert": self.vwe.lm_expert}
        self.handles, self.buf, self.valid = [], {}, {}

    def _hook(self, name, idx):
        def fn(module, args):
            self.buf[name][idx] = args[0].detach().float()
        return fn

    def __enter__(self):
        for name, model in self.models.items():
            for i, layer in enumerate(model.layers):
                self.handles.append(layer.input_layernorm.register_forward_pre_hook(self._hook(name, i)))
            self.handles.append(model.norm.register_forward_pre_hook(self._hook(name, len(model.layers))))
        orig_forward = self.vwe.forward

        def wrapped(*args, **kwargs):
            am, embs = kwargs["attention_mask"], kwargs["inputs_embeds"]
            p = embs[0].shape[1] if embs[0] is not None else 0
            valid = am.any(-1).cpu()  # у пустых (паддинг) токенов в маске одни False
            self.valid = {"vlm": valid[:, :p], "expert": valid[:, p:]}
            self.buf = {"vlm": {}, "expert": {}}
            return orig_forward(*args, **kwargs)

        self._orig_forward = orig_forward
        self.vwe.forward = wrapped
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        del self.vwe.forward  # снимаем нашу обёртку, и снова работает обычный метод

    def get(self, name):
        n = len(self.models[name].layers)
        reps = [self.buf[name][i] for i in range(n + 1)]
        return reps, self.valid[name]

@torch.no_grad()
def collect_smolvla_similarity(policy, batches, mode="per_sample", seed=0, max_tokens_per_sample=None):
    """Прогоняет калибровочные батчи через модель и считает сходство слоёв.

    Используется обучающий проход: только в нём токены картинок, текста и действий идут через все слои.
    """
    policy.eval()
    acc = {k: clp_core.SimilarityAccumulator(mode=mode, seed=seed, max_tokens_per_sample=max_tokens_per_sample)
           for k in ("vlm", "expert")}
    torch.manual_seed(seed)
    with SmolVLAHiddenRecorder(policy) as rec:
        for batch in batches:
            policy.forward(batch)
            for k in acc:
                reps, valid = rec.get(k)
                acc[k].update(reps, valid)
    return {k: a.result() for k, a in acc.items()}


def combine_scores(s_vlm, s_expert, how="mean"):
    """Объединяет баллы слоя i в VLM и в expert в один: эти слои удаляются вместе."""
    if how == "mean":
        return 0.5 * (s_vlm + s_expert)
    if how == "min":
        return torch.minimum(s_vlm, s_expert)
    if how == "vlm":
        return s_vlm.clone()
    if how == "expert":
        return s_expert.clone()
    raise ValueError(how)


def smolvla_constraint(policy):
    """Ограничение на чередование self/cross-attention для этой модели (или None)."""
    vwe = policy.model.vlm_with_expert
    n = len(vwe.get_vlm_model().text_model.layers)
    every = vwe.self_attn_every_n_layers if "cross" in vwe.attention_mode else -1
    return clp_core.interleave_constraint(n, every) if every > 0 else None

def prune_smolvla_(policy, removed, check=True):
    """Удаляет слои removed сразу из VLM и action expert и обновляет число слоёв в конфиге."""
    vwe = policy.model.vlm_with_expert
    text, expert = vwe.get_vlm_model().text_model, vwe.lm_expert
    n = len(text.layers)
    assert len(expert.layers) == n, "реализовано для num_expert_layers=-1 (expert той же глубины, как в smolvla_base)"
    removed = sorted(set(removed))
    cons = smolvla_constraint(policy)
    if check and cons is not None and not cons(tuple(removed)):
        raise ValueError(f"{removed}: после удаления сломается чередование self/cross-attention "
                         f"(каждые {vwe.self_attn_every_n_layers} слоя). Удаляйте подряд идущие пары.")
    kept = clp_core.kept_from_removed(n, removed)
    for model in (text, expert):
        model.layers = nn.ModuleList([model.layers[i] for i in kept])
        for new_idx, layer in enumerate(model.layers):
            if hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = new_idx
    for cfg in (expert.config, vwe.config.text_config):
        cfg.num_hidden_layers = len(kept)
        if isinstance(getattr(cfg, "layer_types", None), list) and len(cfg.layer_types) >= n:
            cfg.layer_types = [cfg.layer_types[i] for i in kept]
    vwe.num_vlm_layers = vwe.num_expert_layers = len(kept)
    policy.config.num_vlm_layers = len(kept)
    policy.clp_info = {"original_num_layers": n, "removed": removed, "kept": kept}
    return policy


def save_pruned_smolvla(policy, out_dir, preprocessor=None, postprocessor=None):
    """Сохраняет обрезанную модель как обычный чекпоинт LeRobot и список удалённых слоёв в clp_info.json."""
    out = Path(out_dir)
    policy.save_pretrained(out)
    for proc in (preprocessor, postprocessor):
        if proc is not None:
            proc.save_pretrained(out)
    (out / "clp_info.json").write_text(json.dumps(policy.clp_info, indent=2))
    return out
