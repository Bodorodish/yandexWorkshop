"""Последовательное обучение и оценка. Повторный запуск пропускает готовые этапы."""
import os
from pathlib import Path
import subprocess
import sys
import time
import json

CASES = {
    'baseline': [],
    'max_iters_500': ['--max_iters', '500'],
    'box_target_strong': ['--reward', 'box_target', '--weight', '40.0'],
    'qpos_strong': ['--reward', 'robot_target_qpos', '--weight', '30.0'],
    'box_target_half': ['--reward', 'box_target', '--weight', '4.0'],
}


def call(args, log):
    print(time.strftime('%H:%M:%S'), *args, flush=True)
    with log.open('w') as stream:
        subprocess.run([sys.executable, '-u', *args], stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    os.chdir(Path(__file__).resolve().parent)
    device = os.environ.get('DEVICE', 'cpu')
    os.environ.setdefault('OMP_NUM_THREADS','2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(Path('.jax_cache').resolve()))
    os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
    for name, change in CASES.items():
        out = Path('logs') / name
        out.mkdir(exist_ok=True, parents=True)
        if not (out / 'time.json').is_file():
            if list(out.glob('model_*.pt')):
                raise RuntimeError(f'В {out} есть незавершённое обучение. Переместите его перед новым запуском.')
            call(['train.py', '--device', device, '--exp_name', name, *change], out / 'training.txt')
        run = json.loads((out / 'run.json').read_text())
        model = max(out.glob('model_*.pt'), key=lambda p:int(p.stem.split('_')[-1]))
        assert model.stem == f"model_{run['iterations']-1}" and run['device']==device
        dest = out / 'episodes.json'
        if not dest.exists():
            call(['inference.py', '--device', device, '--checkpoint', str(model),
                  '--episodes', '10', '--metrics', str(dest)], out / 'inference.txt')
    print('Серия завершена', flush=True)


if __name__ == '__main__':
    main()
