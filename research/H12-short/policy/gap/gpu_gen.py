from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent/'novel'
for line in (orig/'gpu.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree14.cu').read_text()
s=replace(s,'if(variant<0 || variant>15)','if(variant<0 || variant>21)')
s=s.replace('variant12>=10','unigram15()').replace('variant12<10','!unigram15()')
s=replace(s,'__device__ __constant__ int variant12;',"""__device__ __constant__ int variant12;
__device__ __forceinline__ bool unigram15(){
    return variant12>=10 && (variant12<16 || (variant12&1));
}""")
s=replace(s,'    const bool mod_edge=variant==3 || variant==6;',"""    const bool mod_edge=variant==3 || variant==6;
    const float smooth=variant12<18?.20f:(variant12<20?.12f:.16f);""")
origline='l=fmaf(ctl.table[56+2*branch],l,l);'
assert s.count(origline)==2
s=s.replace(origline,"""float contrast=ctl.table[56+2*branch];
                if(variant12>=16){
                    float confidence=fmaxf(-1.f,fminf(0.f,__fsub_rn(__fsub_rn(high,10.f),6.f)*.25f));
                    contrast=__fadd_rn(contrast,__fmul_rn(confidence,smooth));
                }
                l=fmaf(contrast,l,l);""",1)
(root/'tree15.cu').write_text(s)
