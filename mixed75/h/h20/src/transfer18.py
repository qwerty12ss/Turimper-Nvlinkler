"""Authenticated, one-request IPC. Only trusted local processes can sign a grant."""
import ctypes as C
import hashlib,hmac,math,os,re,secrets,struct,time,stat
from pathlib import Path
from session14 import read_key, mac

HEADER='x-h18-adapter'
ARG='_h18_local'
VECTOR=struct.Struct('<128f')
ZERO=bytes(VECTOR.size)
BASE=Path('/dev/shm')
import council
def good(state):
    if isinstance(state,bytes) and len(state)==council.POOL.size:return council.valid(state)
    if not isinstance(state,bytes) or len(state)!=VECTOR.size:return False
    x=VECTOR.unpack(state)
    return all(math.isfinite(a) for a in x) and all(abs(v)<=3 if j%32<16 else 0<=v<=1e16 for j,v in enumerate(x))
def folder(nonce):
    if not isinstance(nonce,str) or not re.fullmatch('[a-f0-9]{32}',nonce):raise ValueError('bad request nonce')
    return BASE/('h19-'+nonce)
def valid(path):
    try:
        s=path.lstat()
        return stat.S_ISDIR(s.st_mode) and not s.st_mode&0o077 and s.st_uid==os.geteuid()
    except OSError:return False
def offer(key,scope,state):
    if not key or not scope or not good(state):raise ValueError('invalid proposal')
    nonce=secrets.token_hex(16)
    p=folder(nonce)
    p.mkdir(mode=0o700)
    try:
        (p/'initial').write_bytes(state)
        deadline=str(int(time.time())+180)
        proof=mac(key,'h19/request',scope,deadline,nonce,state.hex())
        return nonce,'.'.join((deadline,nonce,proof))
    except BaseException:
        discard(nonce)
        raise
def discard(nonce):
    p=folder(nonce)
    if not valid(p):return
    for name in ('initial','0','1'):
        (p/name).unlink(missing_ok=True)
    try:p.rmdir()
    except FileNotFoundError:pass
def forward(raw,req,scope):
    # Strip user-controlled worker arguments even for an invalid or missing proof.
    extra=getattr(req,'vllm_xargs',None)
    if extra:extra.pop(ARG,None)
    if not scope or raw is None:return
    tags=raw.headers.getlist(HEADER)
    if len(tags)!=1:return
    parts=tags[0].split('.')
    if len(parts)!=3:return
    expiry,nonce,got=parts
    if not re.fullmatch('[0-9]{10}',expiry) or not re.fullmatch('[0-9a-f]{64}',got):return
    if not 0<int(expiry)-int(time.time())<=180 or not re.fullmatch('[0-9a-f]{32}',nonce):return
    p=folder(nonce)
    if not valid(p):return
    try:state=(p/'initial').read_bytes()
    except OSError:return
    key=read_key()
    if not key or not good(state) or not hmac.compare_digest(got,mac(key,'h19/request',scope,expiry,nonce,state.hex())):return
    signature=mac(key,'h19/worker',nonce,state.hex())
    req.vllm_xargs=dict(extra or {},**{ARG:nonce+'.'+signature})
def receive(params):
    extra=getattr(params,'extra_args',None) or {}
    text=extra.get(ARG)
    if not isinstance(text,str) or not re.fullmatch('[0-9a-f]{32}\\.[0-9a-f]{64}',text):return None,ZERO
    nonce,check=text.split('.')
    p=folder(nonce)
    if not valid(p):return None,ZERO
    try:state=(p/'initial').read_bytes()
    except OSError:return None,ZERO
    key=read_key()
    if not key or not good(state) or not hmac.compare_digest(check,mac(key,'h19/worker',nonce,state.hex())):return None,ZERO
    return nonce,state
import journal
def publish(nonce,rank,values):
    if (len(values) not in (journal.SIZE,council.SIZE) and not good(values)) or rank not in (0,1):return False
    p=folder(nonce)
    if not valid(p):return False
    try:
        with (p/str(rank)).open('xb') as f:f.write(values)
        return True
    except OSError:return False
def fetch(nonce,wait=2.0,delivered=None):
    p=folder(nonce)
    end=time.monotonic()+wait
    while valid(p):
        try:a,b=[(p/str(r)).read_bytes() for r in (0,1)]
        except FileNotFoundError:pass
        else:
            if len(a)==len(b)==council.SIZE:
                if a!=b:raise ValueError("TP expert mismatch")
                return council.select(a,delivered)
            if len(a)==len(b)==journal.SIZE:
                if a!=b:raise ValueError("TP journal mismatch")
                state,extra,full,partial=journal.select(a,delivered)
                if not good(state):raise ValueError("invalid state")
                print("H19 trim",extra,full,partial,flush=True)
                return state
            if len(a)==len(b)==VECTOR.size:
                if delivered is not None:raise ValueError('missing journal')
                if not good(a) or a!=b:raise ValueError('disagreement or invalid state')
                return a
        if time.monotonic()>=end:break
        time.sleep(.002)
    raise TimeoutError('no verified TP2 feedback')
