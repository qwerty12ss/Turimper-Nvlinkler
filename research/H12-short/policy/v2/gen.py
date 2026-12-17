from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parent
for line in (orig/'build.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((orig/name).read_bytes()).hexdigest()==digest
for n in ('parameters.inc','h10state.inc','h10feedback.inc'):
    shutil.copyfile(orig/n,root/n)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(orig/'tree12.cu').read_text()
start=s.index('__device__ __constant__ int variant12;')
s=s[:start]+(root/'extra.cuh').read_text()+'\n'+s[start:]
anchor='            context(tree,u,level,i,pred,z);'
assert s.count(anchor)==2
s=s.replace(anchor,'''            if(option13&4)context13(tree,u,level,i,pred,z);
            else context(tree,u,level,i,pred,z);''',1)
s=replace(s,'''        if(threadIdx.x<32)build12(tree,ids,score,unary,draft,arm);''','''        __shared__ int local_ids[112];
        __shared__ float local_unary[112],local_score[1792];
        if(option13&2){
            int i=threadIdx.x;
            if(i<112){
                local_ids[i]=ids[i];
                local_unary[i]=unary[i];
            }
            #pragma unroll
            for(int q=0;q<14;q++)local_score[i+128*q]=score[i+128*q];
            __syncthreads();
            ids=local_ids; unary=local_unary;score=local_score;
        }
        if(threadIdx.x<32)build12(tree,ids,score,unary,draft,arm);''')
s=replace(s,'''    if(!pol.seen)learn_token(tokens[0]);
    for(int j=0;j<n;j++)learn_token(out[j]);
    }
    if(ctl.diag){''','''    if(!(option13&1)){
        if(!pol.seen)learn_token(tokens[0]);
        for(int j=0;j<n;j++)learn_token(out[j]);
    }
    }
    if(option13&1){
        __syncwarp();
        learn13(tokens,out,*count);
    }
    if(ctl.diag){''')
(root/'tree13.cu').write_text(s)
