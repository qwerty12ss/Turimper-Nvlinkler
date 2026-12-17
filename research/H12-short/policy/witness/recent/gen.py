from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'multi/multi.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'bool reuse=witness>=0;',r'''
            bool stale=false;
            if(witness<0 && opt[64] && t && (!opt[70] || z<opt[70])){
                int nprev=0;
                for(int age=1;age<=opt[64] && age<=t && witness<0;age++){
                    auto prior=raw+(t-age)*2169;
                    nprev+=prior[2168];
                    if(opt[68]==3 && age==1)continue;
                    for(int v=opt[69]?0:1;v<8;v++){
                        const int* node=prior+2016+v*16;
                        if((v?node[10]:prior[2152])!=r.token)continue;
                        if(opt[68]==1 && node[9]>=nprev)continue;
                        if(opt[68]==2 && node[9]<nprev)continue;
                        if(opt[65]){
                            bool accepted=node[9]<prior[2168];
                            for(int q=1;accepted&&q<=node[9];q++){
                                if(prior[2016+16*node[q]+10]!=prior[2160+q-1])accepted=false;
                            }
                            if(opt[65]==1&&accepted)continue;
                            if(opt[65]==2&&!accepted)continue;
                        }
                        witness=prior[2144+v];stale=true;break;
                    }
                }
            }
            bool reuse=witness>=0;''')
orig=once(orig,'old_reuse?(shifted?', 'stale?opt[66]:old_reuse?(shifted?')
orig=once(orig,'old_reuse?opt[61]<30.f:', 'stale?opt[67]<30.f:old_reuse?opt[61]<30.f:')
orig=once(orig,'float add=old_reuse?', 'float add=stale?opt[67]:old_reuse?')
(src/'recent.cc').write_text(orig)
