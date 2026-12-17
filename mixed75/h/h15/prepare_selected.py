"""Build only the H15 overlay for a stopped H14 lab. Never copies credentials."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MODULES = ('active14.py', 'quick15.py', 'scale15.py', 'tailguard15.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(base, target, context, build):
    if target.exists() or target.is_relative_to(base) or target.is_relative_to(HERE):
        raise ValueError('Choose a new directory outside the base and H15')
    for key, expected in json.loads((HERE / 'inputs.json').read_text()).items():
        if digest(base / key) != expected:
            raise ValueError(f'Unexpected H14 input {key}')
    settings = json.loads((HERE / 'selected.json').read_text())
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        stage = work / 'files'
        stage.mkdir()
        for name in MODULES:
            shutil.copyfile(HERE / 'src' / name, stage / name)
        for key in ('policy12', 'apc13-mode', 'mode13'):
            (stage / key).write_text(json.dumps(settings[key]) + '\n')
        (stage / 'state').mkdir()
        for key, value in {
            'which6': settings['which6_by_context'][str(context)],
            'draft_mode': str(settings['draft_mode']),
            'draft_diag': '0',
            'active7.json': json.dumps(dict(mode=settings['active7_mode'], meter=False, audit=False)),
            'audit_path': '',
            'state/mode': settings['state/mode'],
        }.items():
            (stage / key).write_text(value)
        if build:
            for name in ('scale15.cu', 'build.sh'):
                shutil.copyfile(HERE / 'src' / name, work / name)
            subprocess.run(['bash', 'build.sh'], cwd=work, check=True)
            shutil.copyfile(work / 'libscale15.so', stage / 'libscale15.so')
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('h14', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--context-k', choices=(128, 256, 512), default=512, type=int)
    parser.add_argument('--compile', action='store_true', help='required before using the overlay')
    ns = parser.parse_args()
    materialize(ns.h14.resolve(strict=True), ns.target.resolve(), ns.context_k, ns.compile)
    print('H15 delta ready.' if ns.compile else 'Configuration and Python only. CUDA build still required.')
