"""Дождаться активной серии либо запустить её, затем собрать результаты."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
import zipfile
from tune import TRIALS, ROOT, OUT

os.chdir(ROOT)
OUT.mkdir(parents=True, exist_ok=True)


def active():
    with (OUT/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def status():
    for name, (_, n, _) in TRIALS.items():
        folder = OUT/name
        if not (folder/f'eval_{n-1}.json').exists():
            log = folder/'train.log'
            info = 'запуск'
            if log.exists():
                with log.open('rb') as f:
                    f.seek(max(0,log.stat().st_size-8192))
                    lines = f.read().decode(errors='replace').splitlines()
                info = next((s.strip() for s in reversed(lines) if 'Learning iteration' in s), info)
            print(time.strftime('%H:%M'),name,info,flush=True)
            return
    print('Все эксперименты оценены.',flush=True)


def pack():
    tmp = ROOT/'results.zip.tmp'
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for folder in [ROOT/'logs/baseline',*(OUT/name for name in TRIALS)]:
            for path in folder.glob('*.json'):
                json.loads(path.read_text())
                z.write(path,path.relative_to(ROOT))
        for path in [OUT/'results.csv',OUT/'series.log',ROOT/'tune.py']:
            if path.exists():
                z.write(path,path.relative_to(ROOT))
    tmp.replace(ROOT/'results.zip')


if __name__ == '__main__':
    status()
    if '--status' in sys.argv:
        print('Серия выполняется' if active() else 'Нет активного запуска')
        sys.exit()
    if '--pack' not in sys.argv:
        if active():
            print('Обучение уже идёт. Ожидаю завершения.',flush=True)
            while active():
                time.sleep(60)
                status()
        else:
            with (OUT/'series.log').open('a') as log:
                subprocess.run([sys.executable,'-u','tune.py'],stdout=log,stderr=subprocess.STDOUT,check=True)
        for name, (_,n,_) in TRIALS.items():
            if not (OUT/name/f'eval_{n-1}.json').exists():
                sys.exit('Серия прервана. Проверьте logs/tuning/series.log и пришлите его.')
    pack()
    if "--pack" not in sys.argv and (ROOT/"logs/baseline/episodes.json").exists():
        from bundle import build
        build()
    print('Готово:', ROOT/'results.zip')
