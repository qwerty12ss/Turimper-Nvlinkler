"""Generate separately loadable candidate-only vocabulary variants."""
from pathlib import Path
import sys,subprocess
out=Path(sys.argv[1])
s=subprocess.check_output(['patch','-s','-o','-','experiments/draft/branch.cu','experiments/draft/vocab_base.diff'],text=True).replace('#include "../sm75.cu"','#include "sm75.cu"').replace('#include "tp_draft.cuh"','#include "decode/tp_draft.cuh"')
s=s.replace('static int mode;', '''static int mode;
static int common=0;
static float adjustment[2];
extern "C" int subset(int n,float first,float second){
    if(n%4096 || n<0 || n>65536)return -1;
    common=n;adjustment[0]=first;adjustment[1]=second;
    return 0;
}
__global__ void fixed_ids(int* ids){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    ids[i]=i;
}
__global__ void correct(float* scores,const int* ids,const float* previous,const Command* c,int begin,float alpha){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    scores[i]+=alpha*previous[c->row*V+begin+ids[i]];
}
''')
s=s.replace('int offset,int width){','int offset,int width,int fixed){').replace('float v=l<((V/2)/width)?','float v=l<((V/2)/width)&&j>=fixed?')
s=s.replace('int n=mode?mode*4096:V/2;','int n=mode?mode*4096+(d?0:common):V/2;')
s=s.replace('    maximum<false>', '''    float alpha=adjustment[j>0];
    if(mode&&alpha!=0)correct<<<n/256,256,0,s>>>(u->scores,u->ids,a.logits,&p[0]->cmd,d*V/2,alpha);
    int base=d?(mode?(mode*4096+common)/512:n/512):0;
    maximum<false>''')
s=s.replace('p[0]->best+d*(n/512),p[0]->winners+d*(n/512)','p[0]->best+base,p[0]->winners+base')
s=s.replace('''        pick<<<1024*mode,128,0,main>>>(a.logits,&u->cmd,u->ids,0,4096*mode);''','''        if(common)fixed_ids<<<common/256,256,0,main>>>(u->ids);
        pick<<<1024*mode,128,0,main>>>(a.logits,&u->cmd,u->ids+common,0,4096*mode,common);''')
s=s.replace('p[1]->ids,V/2,4096*mode);','p[1]->ids,V/2,4096*mode,0);')
s=s.replace('int size=mode?mode*16:512;', 'int size=mode?mode*16+common/512:512;')
s=s.replace('<<<1,size<32?32:size,0,main>>>','<<<1,(size+31)/32*32,0,main>>>')
s=s.replace('        mode=reduce_vocab;','''        mode=reduce_vocab;
        if(mode && (mode*4096+common>V/2)) throw std::runtime_error("MTP subset exceeds per-GPU projection");''')
out.write_text(s)
