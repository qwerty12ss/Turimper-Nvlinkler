"""Produce a local H14 delta without touching the H13 base, credentials or services."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MODULES = ['pair16','route14','qsa14_01','qsa14_10','qsa14_11','pipeline12c','pipeline14']


def materialize(base, target, context, build):
    if target.exists() or target.is_relative_to(base) or target.is_relative_to(HERE):
        raise ValueError('Choose a new path outside H13 and the checkout')
    settings = json.loads((HERE / 'selected.json').read_text())
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        stage = work / 'files'
        subprocess.run([sys.executable, '-B', str(HERE / 'overlay.py'), str(base), str(stage)], check=True)
        for name in ('policy12','apc13-mode','mode13'):
            (stage / name).write_text(json.dumps(settings[name])+'\n')
        (stage/'state').mkdir(exist_ok=True)
        for name,value in {
            'which6':settings['which6_by_context'][str(context)],
            'draft_mode':str(settings['draft_mode']),
            'draft_diag':'0',
            'state/mode':settings['state/mode'],
            'active7.json':json.dumps(dict(mode=settings['active7_mode'],meter=False,audit=False)),
            'audit_path':''
        }.items():
            (stage / name).write_text(value)
        if build:
            directory = work / 'build'
            subprocess.run(['bash', str(HERE / 'src/build14.sh')],
                           env=dict(os.environ, BUILD14=str(directory)), check=True)
            for name in MODULES:
                shutil.copyfile(directory/(name+'.so'), stage/(name+'.so'))
            if (directory/'trace14.so').is_file():
                shutil.copyfile(directory/'trace14.so', stage/'trace14.so')
        for f, rec in json.loads((HERE/'overlay.json').read_text()).items():
            if hashlib.sha256((stage/f).read_bytes()).hexdigest()!=rec['after']:
                raise ValueError(f'Unexpected file after build: {f}')
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
    return target


if __name__ == '__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('h13',type=Path)
    ap.add_argument('target',type=Path)
    ap.add_argument('--context-k',choices=(128,256,512),default=512,type=int)
    ap.add_argument('--compile',action='store_true')
    ns=ap.parse_args()
    materialize(ns.h13.resolve(strict=True),ns.target.resolve(),ns.context_k,ns.compile)
    print('H14 delta ready. No server, router or session authority was started.')
