from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'replay.cc').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
orig=once(orig,'struct Entry { uint32_t key; int next,run; };','struct Entry { uint32_t key; int next,run,seen,hits; };')
orig=once(orig,'Entry tab[32768];','Entry tab[32768];Entry single[8192];')
orig=once(orig,'if(i%2){\n                auto& slot=tab[key%32768];','''if(!i || i%2){
                auto& slot=i?tab[key%32768]:single[key%8192];''')
orig=once(orig,'slot={key,t,n};','''int occurrences=slot.key==key?slot.seen:0;
                int hits=slot.key==key?slot.hits:0;
                slot={key,t,n,occurrences+1,hits+int(n>1)};''')
orig=once(orig,'int pred=-1,cur=u;','int pred=-1,cur=u,latest=0,stability=0;Entry one{};')
orig=once(orig,'if(j%2){\n                    auto& en=hist.tab[h%32768];','''if(j==0){
                    auto &s=hist.single[h%8192];
                    if(s.key==h&&s.run)one=s;
                }
                if(j%2){
                    auto& en=hist.tab[h%32768];''')
orig=once(orig,'r.histmatch=1+j;r.run=en.run;','r.histmatch=1+j;r.run=en.run;latest=en.seen;stability=en.hits;')
orig=once(orig,'r.predicted=pred;','''bool single=false;
            if(pred<0 && one.run>=opt[27] && (one.seen<=1 || one.hits>=opt[28]*(one.seen-1)) && opt[29]>.0f){
                pred=one.next;z=opt[29]*(one.run>=2?opt[30]:1.f);
                latest=one.seen;stability=one.hits;
                r.histmatch=1;r.run=one.run;single=true;
            }
            float trust=1.f;
            if(pred>=0 && !single){
                if(latest>=2 && stability<opt[31]*(latest-1))trust*=opt[32];
                if(latest>=2 && stability>=opt[31]*(latest-1))trust*=opt[33];
                if(latest==1)trust*=opt[34];
                if(r.histmatch==2)trust*=opt[35];
                if(r.histmatch==4)trust*=opt[36];
                if(r.histmatch>=6)trust*=opt[37];
                if(r.run>1)trust*=opt[38];
            }
            r.predicted=pred;''')
orig=once(orig,'1.5f*z*(branch?1.4f:1.f)*opt[0]','1.5f*z*trust*(branch?1.4f:1.f)*opt[0]')
orig=once(orig,'r.sub=!seen&&z>=opt[2]&&pred>=0;','''r.sub=!seen&&(single?opt[39]<30.f:z>=opt[2]*opt[40])&&pred>=0;''')
orig=once(orig,'float add=clamp(1.4f*z*opt[3]-4.f,-6.f,3.f);','''float add=single?opt[39]+(r.run>=2?opt[41]:0.f):clamp(1.4f*z*opt[3]*trust-4.f,-6.f,3.f);''')
(src/'history.cc').write_text(orig)
