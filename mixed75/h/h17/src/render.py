"""Construct the exact SM75 candidate from H12 sources and the CUDA addition."""
from pathlib import Path

def render(src:Path):
    T=Path(__file__).resolve().parents[1]
    s=(src/'tree20.cu').read_text()
    i=s.index('// A warp-wide tie')
    s=s[:i]+(T/'src/gpu.inc').read_text()+'\n'+s[i:]
    def sub(s,old,new):
        assert old in s,old
        return s.replace(old,new,1)
    s=sub(s,'float factor=branch?fork_decay:decay;', 'int bin17=0;float factor=branch?fork_decay:decay;')
    s=sub(s,'int cell=level*8+branch*4+bin;','bin17=bin;int cell=level*8+branch*4+bin;')
    s=sub(s,'own=mass[u]*factor*w/fmaxf(sum,1.e-30f);','''own=mass[u]*factor*w/fmaxf(sum,1.e-30f);
            if(variant17 && variant12==38){
                bool ins=sub&&i==15;
                int id17=ins?pred:tok;
                int match=z>=3.5f?8:z>=2.3f?6:z>=1.1f?4:z>0?2:0;
                bool fromInsert=u && tree[u].candidate==15&&injected[tree[u].parent]>=0;
                own=mass[u]*prob17(u,i,level,branch,col[u],tree[u].ordinal,id17,ins,
                      unary[level*16+i],unary[level*16],edge,high,factor,w/sum,z,
                      pred==id17,reuse,fromInsert,mass[u],match,bin17,float(id17==(u?tree[u].token:pol.prev[0])));
            }''')
    s=sub(s,'    if(ctl.diag){\n        __syncwarp();\n        record10', '''    if(variant17 && variant12==38){
        __syncwarp();
        update17(target,tokens,path,out,*count);
    }
    if(ctl.diag){
        __syncwarp();
        record10''')
    return s
