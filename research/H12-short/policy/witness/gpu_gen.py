from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent/'gap'
for line in (orig/'gpu.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree15.cu').read_text()
s=replace(s,'if(variant<0 || variant>21)','if(variant<0 || variant>29)')
s=replace(s,'__device__ uint4 single14[8192];',"""__device__ uint4 single14[8192];
// At most seven hypotheses from the immediately preceding completed window.
__device__ uint2 witness16[8];
__device__ __forceinline__ unsigned key16(int tok,int level){
    return ((unsigned(tok)+1u)<<3)|unsigned(level);
}""")
s=replace(s,' return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(single14),s):e;',""" if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(q,0,sizeof(single14),s);
 if(e!=cudaSuccess)return e;
 e=cudaGetSymbolAddress(&q,witness16);
 return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(witness16),s):e;""")
s=replace(s,'    const float smooth=variant12<18?.20f:(variant12<20?.12f:.16f);',"""    const float smooth=variant12<18||variant12>=22?.20f:(variant12<20?.12f:.16f);
    const bool calibrated=(variant12>=16 && variant12<22) || variant12==26 || variant12==27;
    const bool use16=variant12>=22;
    const float bonus16=(variant12==24 || variant12==25)?4.f:6.f;
    uint2 witness=make_uint2(0,0);
    if(use16 && i<8)witness=witness16[i];""")
s=replace(s,'                if(variant12>=16){','                if(calibrated){')
s=replace(s,'            if(once){pred=backup;z=.75f;}',"""            if(once){pred=backup;z=.75f;}
            bool reuse=false;
            if(use16){
                unsigned key=key16(level?tree[u].token:pol.prev[0],level);
                unsigned matching=__ballot_sync(0xffff,witness.x==key);
                int from=max(0,__ffs(matching)-1);
                int recommendation=__shfl_sync(0xffff,int(witness.y),from,16);
                reuse=matching!=0;
                if(reuse)pred=recommendation;
            }""")
s=s.replace('float x=edge+(tok==pred?gain*z*(side[u]?fork_gain:1.f):0.f)', 'float x=edge+(tok==pred?(reuse?bonus16:gain*z*(side[u]?fork_gain:1.f)):0.f)',1)
s=replace(s,'bool sub=(once?variant12!=15:z>=1.1f)','bool sub=(reuse?variant12<28:once?variant12!=15:z>=1.1f)')
s=replace(s,'float add=once?', 'float add=reuse?0.f:once?')
s=replace(s,'    if(unigram15()){',"""    if(variant12>=22){
        __syncwarp();
        int i=threadIdx.x;
        if(i<8){
            uint2 pair=make_uint2(0,0);
            int level=tree[i].depth-*count;
            if(i && level>=0 && unsigned(tree[i].token)<248320u && unsigned(target[i])<248320u)
                pair=make_uint2(key16(tree[i].token,level),unsigned(target[i]));
            witness16[i]=pair;
        }
    }
    if(unigram15()){""")
(root/'tree16.cu').write_text(s)
