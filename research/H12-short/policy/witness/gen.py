from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'novel/history.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'r.predicted=pred;',r'''
            int witness=-1,votes=0,ties=0,best=0;
            if(t && opt[42] && (d || opt[47])){
                auto prev=raw+(t-1)*2169;
                int nprev=prev[2168];
                int head=nprev+d;
                for(int v=1;v<8;v++){
                    const int* node=prev+2016+v*16;
                    if(node[9]!=head || node[10]!=r.token)continue;
                    if(opt[42]==2 && d>1){
                        int ix=u,j=d;
                        while(j>=1 && prev[2016+16*node[nprev+j]+10]==a[ix].token){ix=a[ix].parent;j--;}
                        if(j>=1)continue;
                    }
                    int idea=prev[2144+v];
                    if(!votes){witness=idea;best=v;}
                    ties+=witness==idea;votes++;
                }
            }
            if(opt[45]==1 && z>=1.1f)witness=-1;
            if(opt[45]==2 && z>0)witness=-1;
            if(opt[45]==3 && z>=2.3f)witness=-1;
            if(opt[45]==4 && votes>ties)witness=-1;
            if(opt[45]==5 && votes<2)witness=-1;
            if(opt[45]==6 && branch)witness=-1;
            if(opt[45]==7 && !branch)witness=-1;
            if(opt[45]==8 && d==1)witness=-1;
            if(opt[45]==9 && d>1)witness=-1;
            if(opt[46]==1 && best>4)witness=-1;
            bool reuse=witness>=0;
            if(reuse)pred=witness;
            r.predicted=pred;''')
orig=once(orig,'float bonus=ids[j]==pred?1.5f*z*trust*(branch?1.4f:1.f)*opt[0]:0.f;','float bonus=ids[j]==pred?(reuse?opt[43]:1.5f*z*trust*(branch?1.4f:1.f)*opt[0]):0.f;')
orig=once(orig,'r.sub=!seen&&(single?','r.sub=!seen&&(reuse?opt[44]<30.f:single?')
orig=once(orig,'float add=single?', 'float add=reuse?opt[44]:single?')
orig=once(orig,'float y=std::fma(b0,norm,norm);','float y=std::fma(b0+(opt[46]==2.f?.2f*clamp((high-10.f-6.f)*.25f,-1.f,0.f):0.f),norm,norm);')
(src/'witness.cc').write_text(orig)
