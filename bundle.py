"""Сборка исходников и проверенных чекпоинтов без окружения и временных файлов."""
import argparse
import json
import time
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from series import CASES
from tune import ROOT, OUT, TRIALS

ARCHIVE = ROOT / 'PandaPickCube-code.zip'
SOURCES = '.gitignore README.md requirements.txt run.sh finish.sh config.py device_utils.py train.py inference.py series.py metrics.py verify.py tune.py finish.py bundle.py'.split()


def folders():
    for name in CASES:
        yield ROOT/'logs'/name, ['episodes.json']
    for name, (_, count, _) in TRIALS.items():
        yield OUT/name, [f'eval_{i}.json' for i in sorted({1000,count-1})]


def build(partial=False):
    files = [ROOT/name for name in SOURCES]
    included = 0
    for folder, evaluations in folders():
        if not all((folder/f).is_file() for f in evaluations + ['time.json']):
            if partial:
                continue
            raise FileNotFoundError(f'Нет готовой оценки: {folder}')
        for name in evaluations:
            result = json.loads((folder/name).read_text())
            model = folder / result['checkpoint']
            if model.parent != folder or model.suffix != '.pt' or len(result['episodes']) != 10:
                raise ValueError(str(folder/name))
            with zipfile.ZipFile(model) as checkpoint:
                if checkpoint.testzip() is not None:
                    raise ValueError(str(model))
            files.extend([model, folder/name])
        files.extend(folder/f for f in ('config.json','run.json','time.json'))
        files.extend(folder.glob('events.out.tfevents.*'))
        included += 1
    if included == len(CASES)+len(TRIALS) and (OUT/'results.csv').is_file():
        files.append(OUT/'results.csv')
    with NamedTemporaryFile(dir=ROOT,delete=False,suffix='.tmp') as tmp:
        path = Path(tmp.name)
    try:
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for file in files:
                z.write(file,file.relative_to(ROOT))
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError('Ошибка проверки архива')
        path.replace(ARCHIVE)
    finally:
        path.unlink(missing_ok=True)
    print(f'{ARCHIVE}: экспериментов {included}, моделей {sum(p.suffix==".pt" for p in files)}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--partial',action='store_true')
    args = parser.parse_args()
    if args.wait:
        from finish import active
        while active():
            time.sleep(20)
    build(args.partial)
