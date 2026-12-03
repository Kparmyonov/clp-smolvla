"""Обучение обрезанных моделей: та же валидация, что у бейзлайна, и тот же бюджет обновлений."""
# Тот же цикл обучения, что в baseline.py, но останавливаемся ровно на CLP_TARGET_UPDATES обновлений
# (так учились обрезанные модели и так дообучался baseline после проверки).
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'baseline-seed0'))
import baseline as b

target = int(os.environ['CLP_TARGET_UPDATES'])
history = Path('validation.json')
if history.exists():
    b.history.extend(json.loads(history.read_text()))

# После каждого сохранения смотрим, не пора ли остановиться.
def save(path):
    try:
        b.checkpoint(path)
    except SystemExit as e:
        if e.code != 0:
            raise
    if int(path.name)//8 >= target:
        raise SystemExit(0)

if __name__ == '__main__':
    b.trainer.make_dataloaders = b.loaders
    b.trainer.update_last_checkpoint = save
    b.SmolVLAPolicy.forward = b.evaluate_actions
    b.trainer.main()
