"""Machine-local caches, CPU topology and a private, synthetic H25 warm-up."""
import base64
import ctypes
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time

READY = Path('/dev/shm/h25-ready')
CACHE_DIRS = {
    'XDG_CACHE_HOME': 'xdg',
    'TRITON_CACHE_DIR': 'triton',
    'TORCHINDUCTOR_CACHE_DIR': 'inductor',
    'TORCH_EXTENSIONS_DIR': 'extensions',
    'TORCH_HOME': 'torch',
    'FLASHINFER_WORKSPACE_BASE': 'flashinfer',
    'VLLM_CACHE_ROOT': 'vllm',
    'CUDA_CACHE_PATH': 'cuda',
    'HF_MODULES_CACHE': 'hf-modules',
}


def cache_paths(here, driver):
    # SHA256SUMS covers the launch scripts (including the image digest), kernels
    # and model manifests. Never silently share compiled code across upgrades.
    key = hashlib.sha256((here / 'SHA256SUMS').read_bytes() + b'\0' + driver).hexdigest()[:20]
    root = here / 'cache' / ('sm75-' + key)
    paths = {k: str(root / v) for k, v in CACHE_DIRS.items()}
    for path in (root.parent, root, *map(Path, paths.values())):
        path.mkdir(mode=0o700, exist_ok=True)
        s = path.lstat()
        if path.is_symlink() or s.st_uid != os.getuid() or s.st_mode & 0o077:
            raise PermissionError(f'Use a private cache owned by the installer user: {path}')
    return paths


def cpulist(spec):
    result = set()
    for part in spec.strip().split(','):
        low, _, high = part.partition('-')
        result.update(range(int(low), int(high or low) + 1))
    return result


def gpu_node(buses, pci=Path('/sys/bus/pci/devices')):
    nodes = set()
    if len(buses) != 2:
        return None
    for bus in buses:
        domain, slot = bus.lower().strip().split(':', 1)
        bdf = f'{int(domain, 16):04x}:{slot}'
        if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]', bdf):
            raise ValueError('Bad GPU PCI bus id')
        nodes.add(int((pci / bdf / 'numa_node').read_text()))
    return next(iter(nodes)) if len(nodes) == 1 and -1 not in nodes else None


def rank_cores(cpus, topology=Path('/sys/devices/system/cpu')):
    # One thread per physical core, split across the two TP workers. Keep
    # spare cores for the API and engine when the host has more than 16.
    cores = []
    for cpu in sorted(cpus):
        siblings = topology / f'cpu{cpu}/topology/thread_siblings_list'
        if cpu == min(cpulist(siblings.read_text()) & cpus):
            cores.append(cpu)
    if len(cores) < 16:
        return None
    half = len(cores) // 2
    return '/'.join(','.join(map(str, group)) for group in (cores[:8], cores[half:half+8]))


def pin():
    """Called before importing torch or creating any worker threads."""
    mode = os.getenv('H25_NUMA') or 'auto'
    if mode == 'off':
        print('H25 NUMA disabled', flush=True)
        return
    if mode == 'auto':
        try:
            buses = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=pci.bus_id', '--format=csv,noheader'],
                text=True, timeout=15).splitlines()
            node = gpu_node(buses)
        except (OSError, ValueError, subprocess.SubprocessError):
            node = None
    elif mode.isdecimal():
        node = int(mode)
    else:
        raise ValueError('H25_NUMA must be auto, off or a NUMA node number')
    if node is None:
        print('H25 NUMA no common GPU node, keeping container affinity', flush=True)
        return
    path = Path(f'/sys/devices/system/node/node{node}/cpulist')
    allowed = cpulist(path.read_text()) & os.sched_getaffinity(0) if path.is_file() else set()
    if not allowed:
        if mode == 'auto':
            print('H25 NUMA no eligible local CPUs, keeping container affinity', flush=True)
            return
        raise RuntimeError(f'No allowed CPUs on NUMA node {node}')
    selected = os.getenv('Q4_TP_CORES')
    if selected:
        groups = [set(map(int, group.split(','))) for group in selected.split('/')]
        if len(groups) != 2 or not all(g and g <= allowed for g in groups):
            raise ValueError('Q4_TP_CORES must specify two groups on the selected node. Check H25_NUMA.')
    else:
        try:
            selected = rank_cores(allowed)
        except (OSError, ValueError):
            selected = None
        if selected:
            os.environ['Q4_TP_CORES'] = selected
    os.sched_setaffinity(0, allowed)
    # Docker often restricts set_mempolicy. Do not request elevated capabilities
    # or enforce a hard one-node RAM limit on a model with large CPU offload.
    can_prefer = False
    try:
        # MPOL_PREFERRED is inherited across fork and exec.
        numa = ctypes.CDLL('libnuma.so.1', use_errno=True)
        bits = ctypes.sizeof(ctypes.c_ulong) * 8
        mask = (ctypes.c_ulong * (1 + node // bits))()
        mask[node // bits] = 1 << (node % bits)
        can_prefer = numa.set_mempolicy(1, mask, ctypes.c_ulong(node+1)) == 0
    except (OSError, AttributeError):
        pass
    print(f'H25 NUMA node={node} cpus={len(allowed)} ranks={selected or "inherit"} '
          f'memory={"preferred" if can_prefer else "first-touch"}', flush=True)


def server_up(port):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
    try:
        conn.request('GET', '/health')
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def synthetic_request():
    # A generated image and several full prefill chunks. No benchmark inputs.
    from PIL import Image
    image = Image.new('RGB', (1024, 1024), (32, 96, 180))
    image.paste((225, 160, 45), (512, 0, 1024, 1024))
    png = io.BytesIO()
    image.save(png, format='PNG')
    url = 'data:image/png;base64,' + base64.b64encode(png.getvalue()).decode('ascii')
    text = 'Palette.' + ' blue green red yellow' * 4096 + '\nDescribe both halves of the image.'
    return dict(model='q4-fp8', messages=[dict(role='user', content=[
        dict(type='image_url', image_url=dict(url=url)), dict(type='text', text=text)])],
        seed=7, temperature=0, stream=False, n=1, max_tokens=48, reasoning_effort='high',
        chat_template_kwargs={'enable_thinking':True}, cache_salt=secrets.token_hex(24))


def prime(port):
    from bank18 import Bank
    auth = 'Bearer ' + os.environ['VLLM_API_KEY']
    body = synthetic_request()
    bank = Bank(secrets.token_bytes(32), 'SP')  # in-memory only
    try:
        for step in (1, 2):
            start = time.monotonic()
            ticket = bank.begin('warmup', 'warmup', 'private', auth, body['cache_salt'])
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
            try:
                conn.request('POST', '/v1/chat/completions', json.dumps(body),
                             {'Authorization':auth, 'Content-Type':'application/json', **ticket.headers})
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f'H25 warm-up failed with HTTP {resp.status}')
                result = json.load(resp)
                usage = result['usage']
                cached = usage['prompt_tokens_details']['cached_tokens']
                if (usage['prompt_tokens'] < 4608 or usage['completion_tokens'] < 1 or
                        result['choices'][0]['finish_reason'] not in ('length', 'stop') or
                        (step == 1 and cached != 0) or (step == 2 and cached <= 0)):
                    raise RuntimeError('Unexpected warm-up counters or prefix cache state')
                print(f'H25 warm-up {step}/2 prompt={usage["prompt_tokens"]} cached={cached} '
                      f'output={usage["completion_tokens"]} seconds={time.monotonic()-start:.3f}', flush=True)
            finally:
                conn.close()
                # Discard both the per-request journal and any adaptation.
                if not ticket.closed:
                    bank.finish(ticket, 'error')
    finally:
        bank.close()


def supervise(proc, port, warmup):
    start = time.monotonic()
    try:
        while proc.poll() is None and not server_up(port):
            if time.monotonic() - start > 2400:
                raise TimeoutError('vLLM startup timed out')
            time.sleep(1)
        if proc.poll() is not None:
            raise RuntimeError(f'vLLM exited before warm-up, code {proc.returncode}')
        if warmup:
            prime(port)
        if proc.poll() is not None or not server_up(port):
            raise RuntimeError('vLLM is not healthy after startup')
        READY.touch(mode=0o600, exist_ok=False)
        print(f'H25 READY port={port} warmup={int(warmup)}', flush=True)
        return proc.wait()
    finally:
        READY.unlink(missing_ok=True)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
