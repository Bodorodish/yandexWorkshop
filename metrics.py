"""Извлечение числовых метрик из логов пяти запусков в CSV на stdout."""
import csv
import json
from pathlib import Path
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from series import CASES


def collect(root):
    for name in CASES:
        folder = root / name
        run = json.loads((folder / 'run.json').read_text())
        data = json.loads((folder / 'episodes.json').read_text())
        episodes = data['episodes']
        last = run['iterations'] - 1
        if data['checkpoint'] != f'model_{last}.pt' or [e['seed'] for e in episodes] != list(range(42, 52)):
            raise ValueError(f'{name}: проверьте чекпоинт и seeds оценки')
        events = EventAccumulator(str(folder), size_guidance={'scalars': 0}).Reload()
        reward = events.Scalars('Train/mean_reward')[-1]
        if reward.step != last:
            raise ValueError(f'{name}: неполный лог обучения')
        wins = sum(e['distance_m'] < 0.05 for e in episodes)
        seconds = json.loads((folder / 'time.json').read_text())['seconds']
        yield name, run['iterations'], reward.value, wins, wins / len(episodes), seconds


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'logs'
    writer = csv.writer(sys.stdout)
    writer.writerow(['experiment', 'iterations', 'mean_reward', 'successes', 'success_rate', 'seconds'])
    writer.writerows(collect(root))
