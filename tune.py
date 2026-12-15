"""Серия PPO с нормализацией. Сравнение на фиксированных начальных условиях."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'logs/tuning'
TRIALS = {
    'norm64': (64, 3001, {}),
    'norm128': (128, 1001, {}),
    'grip': (64, 1001, {'gripper_box': 10}),
    'pose': (64, 1001, {'robot_target_qpos': 0.1}),
    'lr': (64, 1001, {'learning_rate': 0.0003}),
    'gamma': (64, 1001, {'gamma': 0.99}),
    'entropy': (64, 1001, {'entropy_coef': 0.005}),
    'epochs': (64, 1001, {'num_learning_epochs': 5}),
}
TRIALS['combined'] = (128, 3001, {k:v for _,_,changes in TRIALS.values() for k,v in changes.items()})


def run(args, log):
    print(time.strftime('%F %T'), *args, flush=True)
    with log.open('w') as stream:
        subprocess.run([sys.executable, '-u', *args], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def evaluate(folder, step):
    target = folder / f'eval_{step}.json'
    if not target.exists():
        tmp = target.with_suffix('.tmp')
        run(['inference.py', '--device', 'cpu', '--checkpoint', str(folder/f'model_{step}.pt'),
             '--seed', '42', '--episodes', '10', '--metrics', str(tmp)], target.with_suffix('.log'))
        tmp.replace(target)
    summarize()


def summarize():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    baseline = ROOT / 'logs/baseline/episodes.json'
    files = ([baseline] if baseline.exists() else []) + sorted(OUT.glob('*/eval_*.json'))
    table = []
    starts = None
    for src in files:
        result = json.loads(src.read_text())
        rows = result['episodes']
        step = int(Path(result['checkpoint']).stem.split('_')[-1])
        init = [(e['seed'], e['start_m'], e['target_m']) for e in rows]
        if starts is None:
            starts = init
        if init != starts or [e['seed'] for e in rows] != list(range(42,52)):
            raise ValueError(f'Несопоставимые старты: {src}')
        for e in rows:
            dist = math.dist(e['end_m'],e['target_m'])
            if not math.isclose(dist,e['distance_m'],abs_tol=1e-6) or (dist < .05) != e['success']:
                raise ValueError(str(src))
        events = EventAccumulator(str(src.parent), size_guidance={'scalars':0}).Reload()
        rewards = {x.step:x.value for x in events.Scalars('Train/mean_reward')}
        table.append([src.parent.name, step+1, rewards.get(step,''), sum(e['reached'] for e in rows),
                      sum(e['grasp'] for e in rows), sum(e['success'] for e in rows)/10,
                      sum(e['distance_m'] for e in rows)/10])
    fields = ['experiment','iterations','mean_reward','reached_10','grasp_10','SR','mean_distance_m']
    with (OUT/'results.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerows([fields,*table])
    print(*fields)
    for row in table:
        print(*row,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--watch-first', action='store_true',help='Первое обучение запущено отдельно')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.status:
        for name in TRIALS:
            log = OUT/name/'train.log'
            if log.exists() and not (log.parent/'time.json').exists():
                print(name, next((l.strip() for l in reversed(log.read_text().splitlines()) if 'Learning iteration' in l), 'Запуск'))
        summarize()
        return
    lock = (OUT/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR=str(ROOT/'.cache/mpl'),
                      JAX_COMPILATION_CACHE_DIR=str(ROOT/'.jax_cache'))
    for name,(envs,iters,changes) in TRIALS.items():
        folder = OUT/name
        folder.mkdir(exist_ok=True)
        done = folder/'time.json'
        if name == 'norm64' and args.watch_first:
            while not done.exists():
                if 'Traceback (most recent call last)' in (folder/'train.log').read_text():
                    raise RuntimeError('См. norm64/train.log')
                if (folder/'model_1250.pt').exists() and not (folder/'eval_1000.json').exists():
                    evaluate(folder,1000)
                time.sleep(20)
        if not done.exists():
            if list(folder.glob('model_*.pt')):
                raise RuntimeError(f'Незавершённая серия: {folder}. Перенесите каталог перед повтором.')
            cmd = ['train.py','--device','cpu','--exp_name','tuning/'+name,'--num_envs',str(envs),
                   '--normalize','--max_iters',str(iters),'--save_interval','250']
            for key, value in changes.items():
                cmd += ['--'+key,str(value)]
            run(cmd,folder/'train.log')
        for step in sorted({1000,iters-1}):
            evaluate(folder,step)
    print('Серия завершена',flush=True)


if __name__ == '__main__':
    main()
