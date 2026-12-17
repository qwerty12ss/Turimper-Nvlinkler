from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent/'recent'
for line in (orig/'gpu.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree18.cu').read_text()
s=replace(s,'static __device__ Policy pol;', 'static __device__ Policy pol;\n'+(root/'prompt19.cuh').read_text())
s=replace(s,' return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(witness16),s):e;',""" if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(q,0,sizeof(witness16),s);
 if(e!=cudaSuccess)return e;
 e=cudaGetSymbolAddress(&q,prefill19);
 return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(prefill19),s):e;""")
s=replace(s,'if(variant<0 || variant>47)return cudaErrorInvalidValue;',"""if(variant<0 || variant>63)return cudaErrorInvalidValue;
    constexpr int mapping[16][2]={
        {40,1},{24,1},{40,2},{24,2},{40,3},{24,3},{30,2},{30,3},
        {46,2},{46,3},{40,4},{24,4},{26,2},{26,3},{3,2},{3,3}};
    int host19=0;
    if(variant>=48){host19=mapping[variant-48][1];variant=mapping[variant-48][0];}
    cudaError_t rc=cudaMemcpyToSymbol(rule19,&host19,sizeof(int));
    if(rc!=cudaSuccess)return rc;""")
s=replace(s,'__device__ __constant__ int variant12;', (root/'joint19.cuh').read_text()+'\n__device__ __constant__ int variant12;')
s=replace(s,'            if(option13&4)context13(tree,u,level,i,pred,z);',"""            int hint=-1,hintlen=0,prevlen=0;
            if(rule19)context19(tree,u,level,i,pred,z,prevlen,hint,hintlen);
            else if(option13&4)context13(tree,u,level,i,pred,z);""")
s=replace(s,'            if(once){pred=backup;z=.75f;}','            if(once){pred=backup;z=.75f;prevlen=1;}')
s=replace(s,'                if(reuse)pred=recommendation;\\n            }'.replace('\\n','\n'),"""                if(reuse)pred=recommendation;
            }
            bool from19=hint>=0 && (rule19==3?(!reuse && hintlen>prevlen):
                rule19==4?(!reuse && z<1.1f):(pred<0||pred==hint));
            float step19=.5f*float(hintlen-2);
            float gain19=rule19==3?4.f:rule19==4?2.f:3.f+step19;
            if(from19)pred=hint;""")
s=replace(s,'float x=edge+(tok==pred?(reuse?', 'float x=edge+(tok==pred?(from19?gain19:reuse?')
s=replace(s,'bool sub=(stale18?', 'bool sub=(from19?true:stale18?')
s=replace(s,'float add=stale18?-1.f:', 'float add=from19?(rule19>=3?0.f:step19):stale18?-1.f:')
(root/'tree19.cu').write_text(s)
