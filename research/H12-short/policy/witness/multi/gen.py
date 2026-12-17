from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'shift/shift.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'bool reuse=witness>=0;',r'''
            bool old_reuse=false;
            if(opt[56]>1 && t>=2 && (witness<0 || (shifted && opt[57]==1))){
                int nprev=(raw+(t-1)*2169)[2168];
                int best_cost=shifted?1:99999;
                for(int age=2;age<=opt[56] && age<=t;age++){
                    auto prior=raw+(t-age)*2169;
                    nprev+=prior[2168];
                    if(nprev>7)break;
                    for(int v=1;v<8;v++){
                        const int* node=prior+2016+v*16;
                        if(node[9]<nprev || node[10]!=r.token)continue;
                        int off=std::abs(node[9]-nprev-d);
                        if(off>opt[58])continue;
                        int cost=opt[57]==2?age*2+(off>0):(off>0);
                        if(cost>=best_cost)continue;
                        old_reuse=true;
                        shifted=off>0;
                        witness=prior[2144+v];best_cost=cost;
                    }
                }
            }
            bool reuse=witness>=0;''')
orig=once(orig,'shifted?opt[49]:', 'old_reuse?(shifted?opt[60]:opt[59]):shifted?opt[49]:')
orig=once(orig,'shifted?opt[50]<30.f:', 'old_reuse?opt[61]<30.f:shifted?opt[50]<30.f:')
orig=once(orig,'float add=shifted?', 'float add=old_reuse?opt[61]:shifted?')
(src/'multi.cc').write_text(orig)
