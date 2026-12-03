"""Обучение бейзлайна с замером времени и ошибкой действий (MAE) на отложенных эпизодах."""
# Обычное обучение lerobot_train, к которому добавлены две вещи:
# 1) регулярно проверяем, насколько точно модель предсказывает действия на отложенных эпизодах;
# 2) останавливаем обучение, когда эта ошибка перестаёт падать.
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts import lerobot_train as trainer

forward = SmolVLAPolicy.forward
make_loaders = trainer.make_dataloaders
update_last = trainer.update_last_checkpoint
errors = []
history = []
batch_index = 0

# Для проверки берём по 10 кадров из каждого отложенного эпизода.
def loaders(*args, **kwargs):
    train, val = make_loaders(*args, **kwargs)
    subset = val.dataset
    frames = subset.dataset.hf_dataset.data.column("episode_index").to_numpy()
    ids = json.loads(Path("episodes.json").read_text())
    assert set(train.dataset.episodes) == set(ids["train"])
    assert set(frames.tolist()) == set(ids["validation"])
    subset.indices = [
        int(part[len(part)//2]) for ep in ids["validation"]
        for part in np.array_split(np.flatnonzero(frames == ep), 10)]
    return train, val

# При проверке считаем не лосс, а среднюю ошибку действий: модель выдаёт 50 действий,
# и мы сравниваем их с тем, что было в демонстрации. Seed фиксирован, чтобы результат повторялся.
def evaluate_actions(self, batch, *args, **kwargs):
    global batch_index
    if self.training:
        return forward(self, batch, *args, **kwargs)
    target = batch["action"]
    with torch.random.fork_rng(devices=[target.device]):
        torch.manual_seed(10000 + batch_index)
        self.reset()
        pred = self.predict_action_chunk(dict(batch))
    batch_index += 1
    delta = (pred - target).abs().mean(dim=-1)
    mask = ~batch["action_is_pad"].bool()
    per_frame = (delta * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    errors.extend(per_frame.detach().cpu().tolist())
    return per_frame.mean(), {}

# При каждом сохранении чекпоинта дописываем точку в validation.json.
def checkpoint(path):
    global batch_index
    update_last(path)
    updates = int(path.name)//8
    assert len(errors) == 400
    history.append({"updates": updates, "held_out_action_mae": float(np.mean(errors))})
    Path("validation.json").write_text(json.dumps(history, indent=2))
    errors.clear()
    batch_index = 0
    # После 8 000 обновлений: если за последние три проверки ошибка упала меньше чем на 1%, заканчиваем.
    if updates >= 8000:
        old_best = min(x["held_out_action_mae"] for x in history[:-3])
        improvement = 1 - min(x["held_out_action_mae"] for x in history)/old_best
        if improvement < .01:
            print(f"Plateau gate at {updates} updates. Checkpoints saved for paired simulation.", flush=True)
            raise SystemExit(0)

# Подключаем всё это к lerobot_train и запускаем.
if __name__ == "__main__":
    trainer.make_dataloaders = loaders
    trainer.update_last_checkpoint = checkpoint
    SmolVLAPolicy.forward = evaluate_actions
    trainer.main()
