"""Measure CUDA window costs separately; replay only public/generated validation prompts."""
class BenchmarkPrefix:
    def __init__(self,session):
        self.s=session
        self.m=session.model
    def start(self,*unused):
        first,n=self.s.prompt(self.s.prefix.ids,True,128)
        return [first]
def trace_prefix(session,tag):
    assert session.prefix is not None
    return trace_live(BenchmarkPrefix(session),tag,limit=96)
