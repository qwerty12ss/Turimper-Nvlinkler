from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent/'next'
for line in (orig/'gpu.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree19.cu').read_text()
s=replace(s,'static __device__ Policy pol;', 'static __device__ Policy pol;\n'+(root/'bridge20.cuh').read_text())
s=replace(s,' return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(prefill19),s):e;',""" if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(q,0,sizeof(prefill19),s);
 if(e!=cudaSuccess)return e;
 e=cudaGetSymbolAddress(&q,bridge20);
 return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(bridge20),s):e;""")
s=replace(s,'if(arm<48||arm>63||','if(arm<48||arm>71||')
s=replace(s,'    return cudaStreamSynchronize(stream);',"""    if(arm>=64){
        uint2 spans[8192]{};
        summarize20(spans,tokens,count);
        e=cudaGetSymbolAddress(&dst,bridge20);
        if(e!=cudaSuccess)return e;
        e=cudaMemcpyAsync(dst,spans,sizeof(spans),cudaMemcpyHostToDevice,stream);
        if(e!=cudaSuccess)return e;
        return cudaStreamSynchronize(stream);
    }
    return cudaStreamSynchronize(stream);""")
s=replace(s,'if(variant<0 || variant>63)return cudaErrorInvalidValue;',"""if(variant<0 || variant>71)return cudaErrorInvalidValue;
    constexpr int bases20[8]={40,24,40,24,50,52,50,52};
    int host20=0;
    if(variant>=64){
        host20=(variant&2)?2:1;
        variant=bases20[variant-64];
    }
    cudaError_t r20=cudaMemcpyToSymbol(mode20,&host20,sizeof(int));
    if(r20!=cudaSuccess)return r20;""")
s=replace(s,'            if(from19)pred=hint;\n            int tok=ids[level*16+i];',"""            if(from19)pred=hint;
            int tok=ids[level*16+i];
            bool span=false;
            if(mode20 && level<6 && pol.seen && !from19 && !reuse && z<1.1f){
                int left=level?tree[u].token:pol.prev[0];
                int guess=suggest20(left,tok,ids+16*(level+1),i);
                if(guess>=0){pred=guess;span=true;}
            }""")
s=replace(s,'float x=edge+(tok==pred?(from19?', 'float x=edge+(tok==pred?(span?2.f:from19?')
s=replace(s,'bool sub=(from19?', 'bool sub=(span?mode20==1:from19?')
s=replace(s,'float add=from19?', 'float add=span?-2.f:from19?')
s=replace(s,'    if(!(option13&1) && !unigram15()){','    if(mode20)commit20(tokens[0],out,n);\n    if(!(option13&1) && !unigram15()){')
(root/'tree20.cu').write_text(s)
d=(orig/'install.py').read_text().replace('arm12<=63','arm12<=71').replace('tree19.so','tree20.so')
assert d.count('arm12<=71')==3
(root/'install.py').write_text(d)
