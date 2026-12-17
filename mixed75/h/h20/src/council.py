"""Versioned, numerical expert state shared by the client and both TP ranks."""
import math, struct
from functools import lru_cache

SIZES = (2, 4, 8, 16, 32)
STRIDE = 36
POOL = struct.Struct('<1156f')
RECORD = 8 + 9 * POOL.size
SIZE = 4 * RECORD

def leader(values):
    return max(range(int(values[0])), key=lambda j: values[36 + j * STRIDE])

def valid(state, count=None):
    if not isinstance(state, bytes) or len(state) != POOL.size:
        return False
    a = POOL.unpack(state)
    if a[0] not in SIZES or (count is not None and count != a[0]):
        return False
    n = int(a[0])
    if not all(map(math.isfinite, a)) or a[3] != leader(a):
        return False
    if not 0 <= a[2] <= a[1] <= 2**24 or any(a[4 + n * STRIDE:]):
        return False
    for j in range(n):
        pos = 4 + j * STRIDE
        x = a[pos:pos + STRIDE]
        if (j == 0 and any(x[:35])) or max(map(abs, x[:16])) > 3:
            return False
        if not all(0 <= v <= 1e16 for v in x[16:32]):
            return False
        if not (abs(x[32]) <= 6 and 0 <= x[33] < 96 and 0 <= x[34] <= 2**24 and 0 <= x[35] <= a[1]):
            return False
    return True

@lru_cache(maxsize=5)
def initial(n):
    if type(n) is not int or n not in SIZES:
        raise ValueError('unsupported pool size')
    x = [0.] * 1156
    x[0] = n
    for e in range(2, n):
        for i in range(16):
            h = ((131 * e + 71 * i) * 2654435761) & 0xffffffff
            x[4 + e * STRIDE + i] = .04 * ((h >> 24) / 127.5 - 1.)
    return POOL.pack(*x)

def transfer(old, new=None):
    """Project EMA or tempered project prior. Never inherit replacement streaks."""
    if not valid(old):
        raise ValueError('bad project state')
    x = list(POOL.unpack(old))
    if new is not None:
        if not valid(new, x[0]):
            raise ValueError('pool mismatch')
        y = POOL.unpack(new)
    x[1:4] = [0.] * 3
    for j in range(int(x[0])):
        off = 4 + STRIDE * j
        for k in range(33):
            i = off + k
            if new is not None:
                x[i] = .75 * x[i] + .25 * y[i]
            else:
                x[i] = min(16., .25 * x[i]) if 16 <= k < 32 else .5 * x[i]
        x[off+33:off+36] = [0.] * 3
    x[3] = leader(POOL.unpack(POOL.pack(*x)))
    return POOL.pack(*x)

def describe(state):
    x = POOL.unpack(state)
    return dict(experts=int(x[0]), seen=int(x[1]), switches=int(x[2]), leader=int(x[3]),
                replacements=int(sum(x[38::STRIDE])), winners=sum(v>0 for v in x[39::STRIDE]))

def select(data, delivered):
    if len(data) != SIZE or type(delivered) is not int or delivered < 1:
        raise ValueError('bad pool journal')
    end = delivered - 1
    wins = sorted((struct.unpack_from('<ii', data, i), i) for i in range(0, SIZE, RECORD)
                  if struct.unpack_from('<i', data, i+4)[0])
    previous = None
    for (offset, n), i in wins:
        if not 1 <= n <= 8 or offset < 0 or previous is not None and previous != offset:
            raise ValueError('non-contiguous journal')
        previous = offset + n
    for (offset, n), i in wins:
        if offset <= end <= offset + n:
            start = i + 8 + POOL.size * (end-offset)
            x = data[start:start + POOL.size]
            if not valid(x):
                raise ValueError('bad delivered pool')
            return x
    raise ValueError('delivered prefix outside journal')
