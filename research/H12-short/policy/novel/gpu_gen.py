from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent/'v2'
for line in (orig/'build.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree13.cu').read_text()
extra=(root/'unigram.cuh').read_text()
a=extra.index('__device__ __forceinline__ void update14')
s=replace(s,'static __device__ Policy pol;', 'static __device__ Policy pol;\n'+extra[:a])
s=replace(s,' return cudaMemsetAsync(p,0,sizeof(Policy),s);',''' e=cudaMemsetAsync(p,0,sizeof(Policy),s);
 if(e!=cudaSuccess)return e;
 void* q=nullptr;
 e=cudaGetSymbolAddress(&q,single14);
 return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(single14),s):e;''')
s=replace(s,'__device__ __constant__ int variant12;',extra[a:]+'\n__device__ __constant__ int variant12;')
s=replace(s,'if(variant<0 || variant>9)','if(variant<0 || variant>15)')
s=replace(s,'int arm=(ctl.mode==3 && !ctl.diag)?variant12:0;','''int arm=(ctl.mode==3 && !ctl.diag)?variant12:0;
    if(arm>=10)arm=arm==11?7:(arm==12?4:(arm==13?1:3));''')
s=replace(s,'            if(option13&4)context13(tree,u,level,i,pred,z);','''            int backup=variant12>=10?predict14(tree,u,level):-1;
            if(option13&4)context13(tree,u,level,i,pred,z);''')
s=replace(s,'            else context(tree,u,level,i,pred,z);','''            else context(tree,u,level,i,pred,z);
            bool once=pred<0&&backup>=0;
            if(once){pred=backup;z=.75f;}''')
s=s.replace('bool sub=inject>0 && z>=1.1f && !present && pred>=0;','bool sub=(once?variant12!=15:z>=1.1f) && !present && pred>=0;',1)
s=replace(s,'float add=fmaxf(-6.f,fminf(3.f,(mod_inject?1.05f:inject)*z-4.f));','float add=once?(variant12==14?-1.f:-2.f):fmaxf(-6.f,fminf(3.f,(mod_inject?1.05f:inject)*z-4.f));')
s=replace(s,'    if(!(option13&1)){','    if(!(option13&1) && variant12<10){')
s=replace(s,'    if(option13&1){','''    if(variant12>=10){
        __syncwarp();
        learn14(tokens,out,*count);
        __syncwarp();
        if(!(option13&1)&&!threadIdx.x){
           if(!pol.seen)learn_token(tokens[0]);
           for(int j=0;j<*count;j++)learn_token(out[j]);
        }
    }
    if(option13&1){''')
(root/'tree14.cu').write_text(s)
