"""Only the private, trusted gateway can issue a session proof. No client-supplied cache key."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib, hmac, json, os, re, time
from pathlib import Path
from stat import S_ISREG

HEADER = 'x-h14-session'
KEY = Path(__file__).with_name('state') / 'h14-signing-key'
CURRENT = ContextVar('h14_render_scope', default=None)
MAX_SECONDS = 180
FORMAT = re.compile(r'v1\.([0-9]{10})\.([0-9a-f]{64})\.([0-9a-f]{64})', re.ASCII)


def read_key():
    """Fail closed on missing, short, symlinked or shared signing material."""
    try:
        fd = os.open(KEY, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            s = os.fstat(fd)
            if (not S_ISREG(s.st_mode) or s.st_mode & 0o077
                    or s.st_uid != os.geteuid() or s.st_size != 32):
                return None
            key = os.read(fd, 33)
            return key if len(key) == 32 else None
        finally:
            os.close(fd)
    except OSError:
        return None


def mac(key, *parts):
    msg = json.dumps(parts, ensure_ascii=True, separators=(',', ':')).encode('ascii')
    return hmac.digest(key, msg, 'sha256').hex()


def issue(key, principal, session, auth, salt=None, session_id=None, *, now=None):
    """Call inside the trusted gateway after authentication, never on a user-supplied ID alone."""
    if len(key) != 32 or not all(isinstance(s, str) and s for s in (principal, session, auth)):
        raise ValueError('missing session authority')
    deadline = int(time.time() if now is None else now) + MAX_SECONDS
    handle = mac(key, 'h14/scope/v1', principal, session)
    proof = mac(key, 'h14/proof/v1', deadline, handle, auth, salt, session_id)
    return f'v1.{deadline}.{handle}.{proof}'


def verify(key, proof, auth, salt, session_id, *, now=None):
    if not key or len(key) != 32 or not auth or not isinstance(proof, str):
        return None
    match = FORMAT.fullmatch(proof)
    if not match:
        return None
    deadline, handle, provided = match.groups()
    delta = int(deadline) - int(time.time() if now is None else now)
    if not 0 < delta <= MAX_SECONDS:
        return None
    want = mac(key, 'h14/proof/v1', int(deadline), handle, auth, salt, session_id)
    if not hmac.compare_digest(want, provided):
        return None
    # Renewing a proof for the same authenticated session preserves a hit.
    return mac(key, 'h14/cache/v1', handle, auth, salt, session_id)


def resolve(raw, request):
    if raw is None:
        return None
    proofs = raw.headers.getlist(HEADER)
    auths = raw.headers.getlist('authorization')
    if len(proofs) != 1 or len(auths) != 1:
        return None
    return verify(read_key(), proofs[0], auths[0], request.cache_salt, request.session_id)


@contextmanager
def rendering(raw, request):
    scope = resolve(raw, request)
    import transfer18
    transfer18.forward(raw,request,scope)
    token = CURRENT.set(scope)
    try:
        # Distinct signed sessions must not share KV entries even on equal public salts.
        if scope:
            request.cache_salt = hashlib.sha256(b'h14/kv/v1' + bytes.fromhex(scope)).hexdigest()
        yield
    finally:
        CURRENT.reset(token)
