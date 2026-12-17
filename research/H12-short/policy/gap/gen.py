from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'novel/history.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'float te=branch?1.35f:1.45f;',"""
            // First evaluate signal at the parent. The clock stops before reading any label.
            float top=uni[16*d], lastlog=uni[16*d+15];
            float gap=top-lastlog;
            if(opt[42]==1.f)gap=high-lastlog;
            if(opt[42]==2.f)gap=top-10.f;
            if(opt[42]==3.f)gap=high-10.f;
            if(opt[42]==4.f)gap=top-uni[16*d+1]+3.f;
            if(opt[42]==5.f)gap=high-top+7.f;
            if(opt[42]==6.f)gap=high-*std::min_element(edge,edge+16)-4;
            if(opt[42]==7.f)gap=top-uni[16*d+3]+1.5f;
            r.gap=gap;r.high=high-lastlog;
            float conf=clamp((gap-6)*.25f,opt[43]==2?-0.f:-1.f,opt[43]==1?0.f:1.f);
            if((opt[44]==1 && branch) || (opt[44]==2 && !branch) || (opt[44]==3 && !d) || (opt[44]==4 && d))conf=0;
            float te=branch?1.35f:1.45f;
""")
orig=once(orig,'float y=std::fma(b0,norm,norm);','float y=std::fma(b0+opt[46]*conf,norm,norm);')
orig=once(orig,'r.factor=factor;','''if(d && opt[45])factor=clamp(factor+opt[45]*conf,0.2f,1.f);
            r.factor=factor;''')
orig=once(orig,'for(int v=1;v<=7;v++){p[15+v]=a[v].mass;}p[23]=u;', '''p[16]=r.gap;p[17]=r.high;p[18]=r.factor;p[19]=r.bin;p[20]=r.num;p[21]=r.histmatch;p[22]=r.depth;p[23]=u;''')
(src/'gap.cc').write_text(orig)
