"""Bounded process-local LRU. A request never changes the scope of any other request."""
from array import array
from collections import OrderedDict
from threading import RLock
import sys
import time


class SegmentCache:
    def __init__(self, native, limit=24 << 20, ttl=180, clock=time.monotonic):
        self.native = native
        self.limit = limit
        self.ttl = ttl
        self.clock = clock
        self.size = 0
        self.mem = OrderedDict()
        self.lock = RLock()

    def expire(self, now):
        while self.mem:
            _, size, at = next(iter(self.mem.values()))
            if self.size <= self.limit and at + self.ttl > now:
                return
            self.mem.popitem(last=False)
            self.size -= size

    def lookup(self, scope, text, *, allow_special=False):
        if not scope or allow_special or type(text) is not str or len(text) < 2048:
            return self.native.tokenize_segment(text, allow_special=allow_special), False
        key = (scope, text)
        with self.lock:
            now = self.clock()
            self.expire(now)
            item = self.mem.pop(key, None)
            if item is not None:
                ids, size, _ = item
                self.mem[key] = (ids, size, now)
                return ids.tolist(), True
        result = self.native.tokenize_segment(text, allow_special=False)
        ids = array('I', result)
        size = sys.getsizeof(ids) + sys.getsizeof(text) + sys.getsizeof(scope) + 512
        if size <= self.limit:
            with self.lock:
                now = self.clock()
                old = self.mem.pop(key, None)
                if old is not None:
                    self.size -= old[1]
                self.mem[key] = (ids, size, now)
                self.size += size
                self.expire(now)
        return result, False
