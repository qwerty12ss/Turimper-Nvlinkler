from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'recent/recent.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'int* results,float* diagnostics)', 'int* results,float* diagnostics,const float* adjust)')
orig=once(orig,'int histmatch, run, predicted,bin;', 'int histmatch, run, predicted,bin,reason,from_insert;')
orig=once(orig,'r.predicted=pred;', '''r.predicted=pred;
            r.reason=stale?5:shifted?4:reuse?3:single?2:pred>=0?1:0;''')
orig=once(orig,'child.col=a[q].sub&&j==15?0:j;', '''child.from_insert=a[q].sub && j==15;
            child.col=child.from_insert?0:j;''')
orig=once(orig,'high=std::max(high,x[k]);', '''if(adjust&&opt[72] && (opt[73]==0 || (opt[73]==1 && !branch) || (opt[73]==2 && branch) || (opt[73]==3 && d==0) || (opt[73]==4 && d>0)) && (!opt[74] || pred<0))
                   x[k]+=adjust[t*112+j]*opt[72];
                high=std::max(high,x[k]);''')
orig=once(orig,'for(int v=1;v<=7;v++){p[15+v]=a[v].mass;}p[23]=u;', '''p[16]=r.from_insert;
                p[17]=r.sub && k==15 && child>=0;
                p[18]=r.predicted;
                p[19]=r.reason;
                p[20]=0;p[21]=-1;
                for(int v=0;v<16;v++)if(ids[16*j+v]==gold[t*7+j]){p[20]=1;p[21]=v;}
                p[22]=r.col;
                p[23]=u;''')
(src/'next.cc').write_text(orig)
