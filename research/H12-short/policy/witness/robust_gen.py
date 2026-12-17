from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src/'witness.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'History hist{};','History hist{};bool matching[8]{};')
orig=once(orig,'const int* node=prev+2016+v*16;','if(!matching[v])continue;const int* node=prev+2016+v*16;')
orig=once(orig,'results[3*t]=accepted;',r'''
        int certified=0;
        for(int v=1;v<8;v++){
            auto node=actual+v*16;
            int dep=node[9];
            bool allow=opt[46]==0.f;
            if(accepted+1==n && opt[46]==10.f)allow=mismatches==0;
            if(accepted+1==n && opt[46]==11.f){
                for(int q=1;q<8;q++){
                    if(dep!=a[q].depth)continue;
                    bool eq=true;int p=q;
                    for(int j=dep;j>0;j--){
                        if(a[p].token!=actual[16*node[j]+10])eq=false;
                        p=a[p].parent;
                    }
                    if(eq)allow=true;
                }
            }
            if(accepted+1==n && opt[46]==12.f)allow=true;
            matching[v]=allow;
            certified+=allow;
        }
        results[3*t]=accepted;''')
orig=once(orig,'results[3*t+2]=eligible;', 'results[3*t+2]=certified;')
(src/'robust.cc').write_text(orig)
