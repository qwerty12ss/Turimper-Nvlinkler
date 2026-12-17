from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src/'next.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'const float* adjust)', 'const float* adjust,const int* prompt,int nprompt)')
orig=once(orig,'    History hist{};',r'''
    History hist{};
    struct Suggestion{uint32_t key;int next;int ambiguous;};
    Suggestion pref[8192]={};
    int limit=int(opt[78]);int start=std::max(0,nprompt-limit);
    if(limit && prompt)for(int j=start+1;j<nprompt;j++){
        unsigned h=2166136261u;
        if(unsigned(prompt[j])>=248320u)continue;
        for(int k=1;k<=8 && j-k>=start;k++){
            if(unsigned(prompt[j-k])>=248320u)break;
            h=History::hash(h,prompt[j-k]);
            if((opt[79]==0&&k%2)||(opt[79]==1&&k==1))continue;
            Suggestion& x=pref[h&8191];
            int same=x.key==h&&x.next;
            int conflict=same&&(x.ambiguous || x.next!=prompt[j]+1);
            x=Suggestion{h,prompt[j]+1,conflict};
        }
    }''')
orig=once(orig,'int pred=-1,cur=u,latest=0,stability=0;', 'int px=-1,len=0;int pred=-1,cur=u,latest=0,stability=0;')
orig=once(orig,'h=History::hash(h,tok);',r'''h=History::hash(h,tok);
                if(limit && (j%2 || opt[79]==2 || (opt[79]==1&&j))){
                    Suggestion e=pref[h&8191];
                    if(e.key==h && e.next && (!opt[80] || !e.ambiguous)){
                        px=e.next-1;len=j+1;
                    }
                }''')
orig=once(orig,'r.predicted=pred;',r'''
            bool lookup=px>=0 && len>=opt[81] && (opt[82]==0 || (opt[82]==1 && pred<0) || (opt[82]==2 && !reuse && z<1.1f) ||
               (opt[82]==3 && (!reuse || shifted || stale) && z<1.1f) || (opt[82]==4 && !reuse && len>r.histmatch) ||
               (opt[82]==5 && (!reuse || (shifted || stale)) && len>r.histmatch) || (opt[82]==6 && len>r.histmatch) ||
               (opt[82]==7 && (pred<0 || pred==px)));
            if(lookup){pred=px;r.reason=6;}
            float pbonus=opt[83]+opt[85]*std::max(0,len-2);
            float pinject=opt[84]+opt[86]*std::max(0,len-2);
            r.predicted=pred;''')
orig=once(orig,'stale?opt[66]:old_reuse?', 'lookup?pbonus:stale?opt[66]:old_reuse?')
orig=once(orig,'stale?opt[67]<30.f:old_reuse?', 'lookup?pinject<30.f:stale?opt[67]<30.f:old_reuse?')
orig=once(orig,'float add=stale?', 'float add=lookup?pinject:stale?')
orig=once(orig,'r.reason=stale?','r.reason=lookup?6:stale?')
(src/'input.cc').write_text(orig)
