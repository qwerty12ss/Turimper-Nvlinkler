"""Materialize H25 over the exact post4 Python base, or run a verified installation."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import signal
import startup
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ENGINE = HERE / 'engine'
MODELS = Path(os.environ.get('H25_MODELS', '/models')).resolve()
PORT = int(os.environ.get('PORT') or '8000')
os.umask(0o077)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(root, entries):
    for name, expected in entries.items():
        p = root / name
        if not p.is_file() or digest(p) != expected:
            raise RuntimeError(f'Missing file or SHA-256 mismatch: {p}')


def pins(name):
    lines = (HERE / (name + '.sha256')).read_text().splitlines()
    return {path: h for h, path in (line.split() for line in lines)}


def snapshot():
    return {k[9:]: v for k, v in pins('snapshot').items() if k.startswith('snapshot/')}


def verify_overlay(root):
    entries = snapshot()
    verify(root, entries)
    # Both cache adapters pin the shipped ELF independently of the manifest.
    for source, key in (('.build/site/vllm/keep_runtime.py', 'RUNTIME_SHA'),
                        ('resident13.py', '_STAGE_SHA')):
        tree = ast.parse((root / source).read_text())
        pins = [ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == key for t in node.targets)]
        if pins != [entries['.build/libstage.so']]:
            raise RuntimeError(f'{source} does not match the shipped libstage.so')


def build():
    base = Path(importlib.util.find_spec('vllm').origin).resolve().parent
    verify(base.parent, json.loads((HERE / 'base.json').read_text()))
    if ENGINE.exists():
        verify_overlay(ENGINE)
        if (ENGINE / 'runtime').read_text().strip() != str(ENGINE / '.build'):
            raise RuntimeError('Installation path changed. Build in a fresh directory.')
        print('H25 engine already installed')
        return
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp) / 'engine'
        dst = stage / '.build/site/vllm'
        shutil.copytree(base, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copytree(HERE / 'snapshot', stage, dirs_exist_ok=True)
        (stage / 'runtime').write_text(str(ENGINE / '.build'))
        (stage / 'state').mkdir(mode=0o700)
        verify_overlay(stage)
        stage.rename(ENGINE)
    print('H25 engine assembled and verified')


def fetch():
    from huggingface_hub import snapshot_download
    sources = [
        ('target','Qwen/Qwen4-35B-A3B-FP8','4d35041fcd017a5608bd83bb65388757919d029c'),
        ('draft','RadixArk/Qwen4-35B-A3B-Dflash2','162f0a55c9d0649a91eaf7d4514df15f6c5c95c8'),
        ('nvfp4','RadixArk/Qwen4-35B-A3B-NVFP4','7d83fac3c8f038eebf69d6373e332853fb5001a7'),
    ]
    for name, repo, commit in sources:
        if name == 'nvfp4' and (MODELS/'packs-d').is_dir():
            continue
        files = (['model.safetensors.index.json'] +
                 [f'model-{i:05d}-of-00011.safetensors' for i in range(6,11)]
                 if name == 'nvfp4' else list(pins(name)))
        snapshot_download(repo_id=repo, revision=commit, allow_patterns=files,
                          local_dir=MODELS/name, max_workers=3)


def packs():
    return json.loads((HERE/'mixed75/packs.json').read_text())


def pack():
    dst = MODELS/'packs-d'
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
            work = Path(tmp)
            for program, args in [('extract', [MODELS/'nvfp4', work]),
                                  ('repack', [work, work/'packs'])]:
                subprocess.run([sys.executable, HERE/'mixed75'/(program+'.py'), *args], check=True)
            verify(work/'packs', packs())
            (work/'packs').rename(dst)
    verify(dst, packs())


def prepare(check=False):
    verify_overlay(ENGINE)
    for name in ('target','draft'):
        verify(MODELS/name, pins(name))
    verify(MODELS/'packs-d', packs())
    sys.path.insert(0,str(ENGINE))
    from launch import launch
    state = ENGINE/'state'
    key = 'configuration-test' if check else os.environ['VLLM_API_KEY']
    args = SimpleNamespace(arm='B',context=512,target=MODELS/'target',draft=MODELS/'draft')
    cmd, env = launch(args,state,PORT,key)
    config = json.loads((state/'env.json').read_text())
    config.update(HYBRID_CLOCK='0',HYBRID_PRECOUNTS='0',HYBRID_CHECK_CACHE='0',KV_BYTES='3770000000')
    env.update(config,MIXED75_PACKS=str(MODELS/'packs-d'),PYTHONDONTWRITEBYTECODE='1')
    env.pop('EXPERT_MAP_DB',None)
    (state/'env.json').write_text(json.dumps(config,indent=2))
    for k,v in {'--max-model-len':'546816','--kv-cache-memory-bytes':config['KV_BYTES'],
                '--limit-mm-per-prompt':'{"image":524288,"video":0,"audio":0}'}.items():
        cmd[cmd.index(k)+1] = v
    cmd.extend(['--enable-auto-tool-choice','--tool-call-parser','qwen4','--enable-force-include-usage',
                '--reasoning-effort-map','{"minimal":"low","medium":"high","max":"xhigh"}'])
    if '--enable-prefix-caching' not in cmd or cmd[cmd.index('--host')+1]!='127.0.0.1':
        raise RuntimeError('H25 must use APC and loopback')
    return cmd,env


def hardware():
    import torch
    if torch.cuda.device_count()!=2:
        raise RuntimeError('Expose exactly two GPUs')
    for i in (0,1):
        p = torch.cuda.get_device_properties(i)
        if (p.major,p.minor)!=(7,5) or p.total_memory < 21*2**30:
            raise RuntimeError('H25 requires two SM75 cards with 22 GiB each')
        if not torch.cuda.can_device_access_peer(i,1-i):
            raise RuntimeError('No bidirectional GPU P2P')
    print('SM75 TP2 P2P OK. Check NV2 separately with nvidia-smi topo -m')


def serve():
    warmup = os.getenv('H25_WARMUP') or '1'
    if warmup not in ('0','1'):
        raise ValueError('H25_WARMUP must be 0 or 1')
    startup.pin()
    driver = Path('/sys/module/nvidia/version').read_bytes().strip()
    paths = startup.cache_paths(HERE, driver)
    os.environ.update(paths)
    print('H25 compiled caches', Path(paths['TRITON_CACHE_DIR']).parent, flush=True)
    hardware()
    cmd,env = prepare()
    state = ENGINE/'state'
    (state/'mode').write_text('B')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='h25-') as tmp:
        path = state/'h14-signing-key'
        path.unlink(missing_ok=True)
        with path.open('xb') as f:
            f.write(secrets.token_bytes(32))
        (ENGINE/'active7.json').write_text(json.dumps(dict(mode='L',meter=False,audit=False,path=tmp)))
        try:
            def stop(signum, frame):
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                raise SystemExit(128+signum)
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            proc = subprocess.Popen(cmd,env=env,cwd=ENGINE/'rev2')
            raise SystemExit(startup.supervise(proc,PORT,warmup=='1'))
        finally:
            path.unlink(missing_ok=True)


def request():
    import http.client
    from contextlib import redirect_stdout
    sys.path.insert(0,str(ENGINE))
    from bank18 import Bank
    from session14 import read_key
    user = 'local'
    session = sys.argv[2] if len(sys.argv)>2 else 'default'
    auth = 'Bearer '+os.environ['VLLM_API_KEY']
    body = json.load(sys.stdin)
    body.update(model='q4-fp8',stream=False,temperature=0,n=1)
    salt = body.get('cache_salt')
    bank = Bank(read_key(),'SP',ENGINE/'state'/'profiles')
    ticket = bank.begin(user,'local',session,auth,salt,body.get('session_id'))
    try:
        conn = http.client.HTTPConnection('127.0.0.1',PORT,timeout=3600)
        conn.request('POST','/v1/chat/completions',json.dumps(body),
                     {'Authorization':auth,'Content-Type':'application/json',**ticket.headers})
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200:
            raise ValueError(data)
        # Keep H19 diagnostics separate from the machine-readable response.
        with redirect_stdout(sys.stderr):
            bank.finish(ticket,data['choices'][0]['finish_reason'],delivered=data['usage']['completion_tokens'])
        print(json.dumps(data,ensure_ascii=False),flush=True)
    finally:
        if not ticket.closed:
            bank.finish(ticket,'error')
        bank.close()


if __name__ == '__main__':
    action = sys.argv[1]
    if action=='ready':
        raise SystemExit(0 if startup.READY.is_file() and startup.server_up(PORT) else 1)
    if action=='request' and not startup.READY.is_file():
        raise SystemExit('H25 is starting. Wait for H25 READY or run ./h25 ready.')
    if action=='check':
        hardware()
        prepare(check=True)
        print('H25 weights, packs, overlay and CLI OK')
    else:
        dict(build=build,fetch=fetch,pack=pack,serve=serve,request=request)[action]()

