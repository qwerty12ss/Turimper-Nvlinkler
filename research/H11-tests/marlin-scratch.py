from pathlib import Path
import os
eng=Path(os.environ['eng'])
src=Path(os.environ['es'])
assert eng.name.startswith('tp2-H11-tests-') and (eng/'STOP').exists()
s=(src/'radix.py').read_text()
a=s.index('    return fused_marlin_moe(')
s=s[:a]+'''    if kwargs.get('stable_rows') and x.shape[0]>8:
        import k7_routes
        tmp=k7_routes.borrow
        if tmp is not None and tmp.active:
            assert torch.cuda.current_stream().cuda_stream==tmp.stream and not torch.cuda.is_current_stream_capturing()
            assert x.shape[1]==2048 and x.shape[0]<=4608 and x.dtype==torch.float16 and ids.shape[1]==8
            flat=tmp.head.view(-1)
            kwargs['intermediate_cache13']=flat[78*524288:222*524288]
            kwargs['intermediate_cache2']=flat[222*524288:240*524288]
            if not tmp.extra.get('marlin',0) and tmp.calls==0:print("H11 Marlin scratch",x.shape,flush=True)
            tmp.extra['marlin']=tmp.extra.get('marlin',0)+1
'''+s[a:]
compile(s,'radix.py','exec')
(eng/'radix.py').write_text(s)
f=eng/'borrow.py'
s=f.read_text()
assert s.count('240*524288:')==2
f.write_text(s.replace('240*524288:','78*524288:'))
