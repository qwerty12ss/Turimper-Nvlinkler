"""Bounded tokenizer cache for one trusted session, CPU study only."""
from array import array
from collections import OrderedDict
from threading import RLock
import sys,time

class SegmentCache:
    def __init__(self,native,limit=24<<20,ttl=180):
        self.native=native
        self.limit=limit
        self.ttl=ttl
        self.mem=OrderedDict()
        self.size=0
        self.lock=RLock()
        self.scope=None
        self.hits=self.covered=self.misses=0

    def begin(self,scope):
        with self.lock:
            if scope!=self.scope or scope is None:
                self.mem.clear()
                self.size=0
            self.scope=scope
            self.hits=self.covered=self.misses=0
            self._expire(time.monotonic())

    def _expire(self,now):
        while self.mem:
            _,(_,size,at)=next(iter(self.mem.items()))
            if self.size<=self.limit and at+self.ttl>=now:return
            self.mem.popitem(last=False)
            self.size-=size

    def tokenize_segment(self,text,*,allow_special=False):
        if allow_special or type(text) is not str or len(text)<2048:
            return self.native.tokenize_segment(text,allow_special=allow_special)
        with self.lock:
            if self.scope is None:
                return self.native.tokenize_segment(text,allow_special=allow_special)
            now=time.monotonic()
            self._expire(now)
            # Exact string equality is required even if hashes collide. The
            # tokenizer instance, version and template are fixed in the lab.
            if text in self.mem:
                ids,n,_=self.mem.pop(text)
                self.mem[text]=(ids,n,now)
                self.hits+=1
                self.covered+=len(ids)
                return ids.tolist()
            self.misses+=1
            r=self.native.tokenize_segment(text,allow_special=False)
            z=array('I',r)
            n=sys.getsizeof(z)+sys.getsizeof(text)+512
            if n<=self.limit:
                self.mem[text]=(z,n,now)
                self.size+=n
                self._expire(now)
            return r
