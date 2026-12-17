from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src/'input.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'    History hist{};',r'''
    History hist{};
    struct Memory{unsigned key;int next,age,run;};
    Memory mem[8192]={};
    int kind=int(opt[87]);
    auto pair=[](int t,int next){return History::hash(History::hash(2166136261u,t),next);};
    auto learn=[&](unsigned key,int tok,int now){
        auto &x=mem[key&8191];
        int run=x.key==key && x.next==tok?x.run+1:1;
        x=Memory{key,tok,now,run};
    };''')
orig=once(orig,'        Node a[8]={};',r'''
        auto make=[&](int tok,int d,int col){
            if(d>=7 || (d==6 && (kind==2||kind==4||kind==5||kind==6)))return 0u;
            if(kind==1)return pair(tok,ids[d*16]);
            if(kind==2||kind==5)return pair(tok,ids[d*16+16]);
            if(kind==6)return pair(ids[d*16],ids[d*16+16]);
            auto selected=[&](int h,int c){
                int best=0;float m=-INFINITY;
                for(int k=0;k<16;k++){
                    float q=score[(16*h+c)*16+k];
                    float s=q-.2f*(q-uni[16*h+k]);
                    if(s>m){m=s;best=k;}
                }
                return best;
            };
            int top=selected(d,col);
            if(kind==3)return pair(tok,ids[d*16+top]);
            if(kind==4)return pair(tok,ids[d*16+16+selected(d+1,top)]);
            return 0u;
        };
        Node a[8]={};''')
orig=once(orig,'            r.predicted=pred;',r'''
            bool associative=false;
            if(kind && t && !lookup){
                unsigned key=make(r.token,d,r.col);
                Memory m=mem[key&8191];
                bool permit=opt[88]==0 || (opt[88]==1&&pred<0) || (opt[88]==2&&(pred<0||pred==m.next)) ||
                     (opt[88]==3&&!reuse&&z<1.1f) || (opt[88]==4&&(!reuse||stale)&&z<1.1f) ||
                     (opt[88]==5&&pred==m.next) || (opt[88]==6&&r.histmatch<4&&!reuse);
                if(opt[94]==1&&m.next==ids[d*16])permit=false;
                if(opt[94]==2&&m.next!=ids[d*16])permit=false;
                if(opt[94]==3&&d>0)permit=false;
                if(opt[94]==4&&d==0)permit=false;
                if(permit&&key&&m.key==key&&m.run>=opt[91]&&(!opt[92]||t-m.age<=opt[92])){
                    associative=true;pred=m.next;r.reason=7;
                }
            }
            r.predicted=pred;''')
orig=once(orig,'lookup?pbonus:', 'associative?opt[89]:lookup?pbonus:')
orig=once(orig,'lookup?pinject<30.f:', 'associative?opt[90]<30.f:lookup?pinject<30.f:')
orig=once(orig,'float add=lookup?', 'float add=associative?opt[90]:lookup?')
orig=once(orig,'        if(!hist.seen){hist.learn(input[0]);',r'''
        if(kind && kind!=5){
            for(int step=0;step<8;step++){
                int m=opt[95]?7-step:step;auto v=actual+16*m;
                int dep=v[9];if(dep>=7)continue;
                if(opt[93]){
                    bool on=dep<n;
                    for(int j=1;on&&j<=dep;j++)if(actual[v[j]*16+10]!=out[j-1])on=false;
                    if((opt[93]==1&&!on)||(opt[93]==2&&on))continue;
                }
                int col=v[11],token=m?v[10]:input[0];
                if(m&&col==15&&ids[16*(dep-1)+15]!=token)col=0;
                unsigned key=make(token,dep,col);
                if(key)learn(key,actual[128+m],t);
            }
        }
        if(!hist.seen){hist.learn(input[0]);''')
orig=once(orig,'for(int j=0;j<n;j++){hist.learn(out[j]);',r'''for(int j=0;j<n;j++){
            if(kind==5&&hist.seen>=2)learn(pair(hist.prev[1],out[j]),hist.prev[0],t);
            hist.learn(out[j]);''')
orig=once(orig,'r.reason=lookup?','r.reason=associative?7:lookup?')
(src/'links.cc').write_text(orig)
