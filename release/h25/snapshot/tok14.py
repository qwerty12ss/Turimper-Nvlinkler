"""Qwen4 native tokenizer. Session scope is an explicit argument at the executor boundary."""
import threading
import time
from segment14 import SegmentCache
from session14 import CURRENT, rendering

lock = threading.Lock()
cache = None


class Proxy:
    def __init__(self, native, cls, pool, scope):
        self.native = native
        self.cls = cls
        self.pool = pool
        self.scope = scope
        self.covered = 0

    def __getattr__(self, key):
        return getattr(self.native, key)

    def tokenize_segment(self, text, *, allow_special=False):
        ids, hit = self.pool.lookup(self.scope, text, allow_special=allow_special)
        if hit:
            self.covered += len(ids)
        return ids

    def _encode_chat_segments(self, segments):
        return self.cls._encode_chat_segments(self, segments)


def run(tok, cls, conv, tools, kwargs, scope=None):
    global cache
    start = time.perf_counter()
    proxy = None
    if scope and hasattr(cls, '_encode_chat_segments'):
        with lock:
            if cache is None or cache.native is not tok:
                cache = SegmentCache(tok)
            proxy = Proxy(tok, cls, cache, scope)
        out = cls.apply_chat_template(proxy, conv, tools=tools, **kwargs)
    else:
        out = tok.apply_chat_template(conv, tools=tools, **kwargs)
    print('H14 encoder', int(proxy is not None), proxy.covered if proxy else 0,
          round(1000 * (time.perf_counter() - start), 3), flush=True)
    return out
