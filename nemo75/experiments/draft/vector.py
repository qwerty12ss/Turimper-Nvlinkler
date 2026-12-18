"""Generate an experimental DSO without patching the live implementation."""
from pathlib import Path
import sys
scratch=Path(sys.argv[1])
p=scratch/'decode/expert.cuh'
s=p.read_text()
a=s.index('static void adaptive(')
b=s.index('    fast<false,true,true>',a)
s=s[:a]+Path('experiments/draft/vector.cuh').read_text()+s[a:b]+''.join(
    f'''    if(expert_mode=={mode}){{
        vec_expert<false,{prmt},{vec}><<<dim3(H/4,T*width),128,0,s>>>(b,in,nullptr,tmp,a,scratch);
        vec_expert<true,{prmt},{vec}><<<dim3(L/4,T*width),128,0,s>>>(b,in,tmp,partial,a,scratch);
        return;
    }}
''' for mode,prmt,vec in [(30,"true","false"),(31,"false","true"),(32,"true","true")])+s[b:]
p.write_text(s)
