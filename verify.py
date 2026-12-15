"""Проверка сохранённой серии. С --replay повторяет оценку в симуляторе."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from metrics import collect

BASE = Path(__file__).resolve().parent
SCALES = dict(box_target=8., gripper_box=4., no_floor_collision=.25, robot_target_qpos=.3)
CHANGES = {'qpos_strong': {'robot_target_qpos': 30.}, 'box_target_strong': {'box_target': 40.},
           'box_target_half': {'box_target': 4.}}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', choices=['one', 'all'])
    parser.add_argument('--logs', type=Path, default=BASE / 'logs')
    args = parser.parse_args()
    reference = None
    for name, count, reward, wins, sr, seconds in collect(args.logs):
        folder = args.logs / name
        cfg = json.loads((folder / 'run.json').read_text())
        model = folder / f'model_{count-1}.pt'
        check(model.is_file() and model.stat().st_size > 0, str(model))
        check(count == (500 if name == 'max_iters_500' else 1001), name)
        check(cfg['scales'] == {**SCALES, **CHANGES.get(name, {})}, name + ': веса')
        check(math.isfinite(reward) and seconds > 0, name + ': лог')
        rows = json.loads((folder / 'episodes.json').read_text())['episodes']
        conditions = (cfg['seed'], cfg['device'], cfg['num_envs'],
                      [(e['start_m'], e['target_m']) for e in rows])
        if reference is None:
            reference = conditions
        check(reference == conditions, name + ': разные условия')
        for e in rows:
            dist = math.dist(e['end_m'], e['target_m'])
            check(math.isclose(dist, e['distance_m'], abs_tol=1e-6)
                  and (dist < .05) == e['success'] and 0 < e['steps'] <= 150, name + ': метрики')
        print(f"{name}: reward={reward:.2f}, достиг куба {sum(e['reached'] for e in rows)}/10, "
              f"подъём {sum(e['grasp'] for e in rows)}/10, SR={wins}/10", flush=True)
        if args.replay == 'all' or (args.replay == 'one' and name == 'baseline'):
            n = 10 if args.replay == 'all' else 1
            with tempfile.TemporaryDirectory() as tmp:
                dst = Path(tmp) / 'replay.json'
                subprocess.run([sys.executable, str(BASE / 'inference.py'), '--device', cfg['device'],
                                '--checkpoint', str(model), '--episodes', str(n), '--seed', '42',
                                '--metrics', str(dst)], check=True, stdout=subprocess.DEVNULL,
                               env={**os.environ, 'OMP_NUM_THREADS':'2','MPLCONFIGDIR':str(BASE/'.cache/mpl')})
                replay = json.loads(dst.read_text())['episodes']
                check(len(replay) == n, name)
                for old, new in zip(rows, replay):
                    check(old['success'] == new['success'] and old['seed'] == new['seed']
                          and math.dist(old['end_m'], new['end_m']) < 1e-4, name + ': результат изменился')
                print(f'Повторено эпизодов: {n}', flush=True)
    print('Проверка данных пройдена. Качество политики оценивается по SR отдельно.')


if __name__ == '__main__':
    main()
