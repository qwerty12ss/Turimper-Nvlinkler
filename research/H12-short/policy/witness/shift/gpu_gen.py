from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent
for line in (orig/'gpu.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree16.cu').read_text()
s=replace(s,'if(variant<0 || variant>29)','if(variant<0 || variant>39)')
s=replace(s,'// At most seven hypotheses from the immediately preceding completed window.','// Up to two earlier completed windows, seven pairs each plus a zero key at slot 0.')
s=replace(s,'__device__ uint2 witness16[8];','__device__ uint2 witness16[16];')
s=replace(s,' || variant12==26 || variant12==27;',' || variant12==26 || variant12==27 || variant12==34 || variant12==35;')
s=replace(s,'    if(use16 && i<8)witness=witness16[i];',"""    const bool two17=variant12>=36;
    const bool adjacent17=variant12==32||variant12==33;
    const int count17=two17?16:8;
    if(use16 && i<count17)witness=witness16[i];""")
s=replace(s,'            bool reuse=false;', '            bool reuse=false,shifted17=false;')
s=replace(s,'                int from=max(0,__ffs(matching)-1);',"""                if(variant12>=30){
                    // The lane owning the current key remains the only writer to its slot.
                    bool hit=(witness.x>>3)==(key>>3);
                    int off=abs(int(witness.x&7)-level);
                    unsigned nearby=__ballot_sync(0xffff,hit&&(!adjacent17 || off==1));
                    if(variant12>=38 && ((nearby|matching)&255)){
                        nearby&=255;matching&=255;
                    }
                    shifted17=matching==0;
                    if(!matching)matching=nearby;
                }
                int from=max(0,__ffs(matching)-1);""")
s=replace(s,'(reuse?bonus16:gain*z*','(reuse?(shifted17?(adjacent17?2.f:3.f):bonus16):gain*z*')
s=replace(s,'bool sub=(reuse?variant12<28:', 'bool sub=(reuse?(variant12!=28 && variant12!=29):')
s=replace(s,'            witness16[i]=pair;',"""            if(variant12>=36){
                // Lane i is the sole reader and writer of i and i+8. Origin
                // slots never move within the half-window, retaining tie order.
                uint2 old=witness16[i];
                unsigned step=unsigned(*count);
                if((old.x&7u)>=step)old.x-=step;
                else old=make_uint2(0,0);
                witness16[i+8]=old;
            }
            witness16[i]=pair;""")
(root/'tree17.cu').write_text(s)
