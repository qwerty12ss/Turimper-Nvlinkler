from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent/'shift'
for line in (orig/'gpu.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree17.cu').read_text()
s=replace(s,'if(variant<0 || variant>39)','if(variant<0 || variant>47)')
s=replace(s,' || variant12==34 || variant12==35;',' || variant12==34 || variant12==35 || variant12>=46;')
s=replace(s,'    const bool two17=variant12>=36;',"""    const bool fallback18=variant12>=40;
    const bool single18=variant12==42||variant12==43;
    const bool two17=variant12>=36 && !single18;""")
s=replace(s,'bool reuse=false,shifted17=false;', 'bool reuse=false,shifted17=false,stale18=false;')
s=replace(s,'unsigned nearby=__ballot_sync(0xffff,hit&&(!adjacent17 || off==1));',"""bool past=(witness.x&7u)==7u;
                    unsigned nearby=__ballot_sync(0xffff,hit&&!past&&(!adjacent17 || off==1));
                    if(fallback18){
                        unsigned backup18=__ballot_sync(0xffff,hit&&past);
                        if(!nearby && !matching && (single18 || z<1.1f)){
                            nearby=backup18;stale18=nearby!=0;
                        }
                    }""")
s=replace(s,'if(variant12>=38 && ((nearby|matching)&255)){','if((variant12==38||variant12==39) && ((nearby|matching)&255)){')
s=replace(s,'bool sub=(reuse?(variant12!=28 && variant12!=29):', 'bool sub=(stale18?(variant12!=44&&variant12!=45):reuse?(variant12!=28 && variant12!=29):')
s=replace(s,'float add=reuse?0.f:once?', 'float add=stale18?-1.f:reuse?0.f:once?')
s=replace(s,"""            if(i && level>=0 && unsigned(tree[i].token)<248320u && unsigned(target[i])<248320u)
                pair=make_uint2(key16(tree[i].token,level),unsigned(target[i]));
            if(variant12>=36){""","""            bool rejected=level>=0;
            if(variant12>=40 && level<0 && unsigned(tree[i].depth)<8u)
                rejected=path[tree[i].depth]!=i;
            if(i && rejected && unsigned(tree[i].token)<248320u && unsigned(target[i])<248320u)
                pair=make_uint2(key16(tree[i].token,level>=0?level:7),unsigned(target[i]));
            if(variant12>=36 && variant12!=42 && variant12!=43){""")
s=replace(s,'                if((old.x&7u)>=step)old.x-=step;',"""                if(variant12>=40){
                    if(old.x)old.x|=7u;
                }else if((old.x&7u)>=step)old.x-=step;""")
(root/'tree18.cu').write_text(s)
