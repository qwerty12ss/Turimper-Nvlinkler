from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'witness.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'bool reuse=witness>=0;',r'''
            bool shifted=false;
            if(witness<0 && opt[48] && t && (d || opt[52]==1)){
                auto prev=raw+(t-1)*2169;
                int nprev=prev[2168],head=nprev+d;
                int cost=999;
                for(int v=1;v<8;v++){
                    const int* node=prev+2016+v*16;
                    int delta=node[9]-head;
                    if(!delta || node[9]<nprev || node[10]!=r.token)continue;
                    if(delta<0 && opt[51]==1)continue;
                    if(delta>0 && opt[51]==-1)continue;
                    int off=std::abs(delta);
                    if(off>opt[48])continue;
                    int c=opt[53]==1.f?0:off;
                    if(c>=cost)continue;
                    if(opt[54] && z>=opt[54])continue;
                    if(opt[55]==1 && branch)continue;
                    if(opt[55]==2 && !branch)continue;
                    witness=prev[2144+v];shifted=true;cost=c;
                }
            }
            bool reuse=witness>=0;''')
orig=once(orig,'reuse?opt[43]:', 'shifted?opt[49]:reuse?opt[43]:')
orig=once(orig,'reuse?opt[44]<30.f:', 'shifted?opt[50]<30.f:reuse?opt[44]<30.f:')
orig=once(orig,'float add=reuse?', 'float add=shifted?opt[50]:reuse?')
(src/'shift.cc').write_text(orig)
