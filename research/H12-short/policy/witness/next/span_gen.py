from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src/'links.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'    struct Suggestion{',r'''
    if(kind>=7 && opt[93])for(int j=std::max(2,nprompt-510);j<nprompt;j++){
        int past=prompt[j-2],middle=prompt[j-1],right=prompt[j];
        if(unsigned(past)>=248320u||unsigned(middle)>=248320u||unsigned(right)>=248320u)continue;
        if(kind==11)learn(pair(middle,right),past,-1);
        else learn(pair(past,right),middle,-1);
    }
    struct Suggestion{''')
orig=once(orig,'                Memory m=mem[key&8191];',r'''
                if(kind>=7 && d<6){
                    int cap=std::min(16,int(opt[92]));
                    if(kind==11){
                        if(d<5)for(int q=0;q<cap;q++){
                            unsigned test=pair(ids[d*16+16],ids[d*16+32+q]);Memory p=mem[test&8191];
                            if(p.key==test&&p.run>=opt[91]){key=test;break;}
                        }
                    }else for(int q=0;q<cap;q++){
                        unsigned test=pair(r.token,ids[d*16+16+q]);Memory p=mem[test&8191];
                        if(p.key!=test||p.run<opt[91])continue;
                        int index=-1;
                        if(kind==8||kind==9||kind==10){
                            for(int k=0;k<16;k++)if(ids[d*16+k]==p.next)index=k;
                            if(kind!=10&&index<0)continue;
                            if(index>=0&&(kind==9||kind==10)){
                                const float* next=score+(16*(d+1)+index)*16;
                                if(*std::max_element(next,next+16)-next[q]>2.0f)continue;
                            }
                        }
                        key=test;break;
                    }
                }
                Memory m=mem[key&8191];''')
orig=once(orig,'&&(!opt[92]||t-m.age<=opt[92])','&&(kind>=7||!opt[92]||t-m.age<=opt[92])')
orig=once(orig,'if(kind && kind!=5){','if(kind>0 && kind<=6 && kind!=5){')
orig=once(orig,'if(kind==5&&hist.seen>=2)learn(pair(hist.prev[1],out[j]),hist.prev[0],t);',r'''
            if((kind==5||(kind>=7&&opt[93]!=1))&&hist.seen>=2){
               if(kind==11)learn(pair(hist.prev[0],out[j]),hist.prev[1],t);
               else learn(pair(hist.prev[1],out[j]),hist.prev[0],t);
            }''')
(src/'span.cc').write_text(orig)
