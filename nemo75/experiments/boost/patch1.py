from pathlib import Path
import os
base=Path(os.environ.get("TURIMPER_STATE",Path.home()/'.local/state/nemo75'))/'sprint/next/decode'
p=base/'packed_gemv.cuh'
s=p.read_text()
s=s.replace('static unsigned wide_flags = 3;', 'static unsigned wide_flags = 3;\nstatic unsigned trials=3;')
s=s.replace('    if (W == 2 ||', '''    if constexpr (W >= 4) {
        if (trials & 1) {
            if constexpr (K == 3072 && !activate) {
                if (n == 9264) {
                    constexpr int cta = W == 6 ? 64 : 128;
                    gemv<W,K,activate,lanes,3><<<n/(3*cta/lanes),cta,0,s>>>(data,x,y,stride);
                    return;
                }
                if constexpr(W>=5) {
                    if(n==131072) {
                        gemv<W,K,activate,lanes,4><<<n/(4*128/lanes),128,0,s>>>(data,x,y,stride);
                        return;
                    }
                }
            }
            if constexpr (K==1536 || (W==4 && (K==4096 || K==2048 || K==6144))) {
                constexpr int cta = K==4096 || K==2048 ? 64:256;
                if(n%(3*cta/lanes)==0) {
                    gemv<W,K,activate,lanes,3><<<n/(3*cta/lanes),cta,0,s>>>(data,x,y,stride);
                    return;
                }
            }
        }
    }
    if (W == 2 ||''')
p.write_text(s)
p=base/'multi.cuh'
s=p.read_text().replace('    int ids[WMAX * 2048];','    int ids[WMAX * 2048], remap[WMAX * 2048], limit;')
s=s.replace('template <int W> __global__ void share_scores', '''// Only the first 2048 candidates of a prefix can be in a global top 2048.
// Keep them in original position order and recover their original IDs after
// the second selection. Padding masks out extra causal rows on the peer.
template<int W> __global__ void limits(Multi *p,int cut,const int *pos){
    int i=threadIdx.x;
    if(!i)p->limit=pos?*pos-cut+2048:cut-1;
    if(!pos && i<W*W)p->scores[(i/W)*parallel_select::N+cut+i%W]=-INFINITY;
}
__global__ void gather_top(Multi *dst,const Multi *src,int cut){
    int i=blockIdx.x*256+threadIdx.x, row=i/2048, t=src->ids[i];
    dst->remap[i]=t;
    dst->scores[row*parallel_select::N+cut-2048+i%2048]=src->scores[row*parallel_select::N+t];
}
__global__ void recover(Multi *u,int cut){
    int i=blockIdx.x*256+threadIdx.x, j=u->ids[i];
    u->ids[i]=j<2048?u->remap[(i/2048)*2048+j]:j+cut-2048;
}
static bool merge_prefix(int w,int cut){
    return (compact75::trials&2)&&cut>=163840&&w>=3;
}
template <int W> __global__ void share_scores''')
s=s.replace('    use(1 - d);\n    CK(cudaStreamWaitEvent(peer, handoff[d]));','''    bool merge=merge_prefix(W,mirror.cut);
    if(merge)limits<W><<<1,64,0,s>>>(u,mirror.cut,pos);
    use(1 - d);
    CK(cudaStreamWaitEvent(peer, handoff[d]));''')
s=s.replace('    share_scores<W><<<','''    if(merge) {
        limits<W><<<1,64,0,peer>>>(p,mirror.cut,nullptr);
        parallel_select::run(W,parallel_select::N,p->scores,&p->limit,p->ids,p->scratch,peer);
        gather_top<<<8*W,256,0,peer>>>(u,p,mirror.cut);
    } else share_scores<W><<<''')
s=s.replace('        if (mode == 2)\n            parallel_select::run', '''        if (mode==2 && (W<=3 || (compact75::wide_flags&1)) && merge_prefix(W,part[layer].cut)) {
            int cut=part[layer].cut;
            parallel_select::run(W,parallel_select::N,u->scores+cut-2048,&u->limit,u->ids,u->scratch,s);
            recover<<<8*W,256,0,s>>>(u,cut);
        } else if (mode == 2)
            parallel_select::run''')
s+='''
extern "C" int experiment(int flags) {
    use(0);
    for(auto &g:windows) if(g){
        if(cudaGraphExecDestroy(g)!=cudaSuccess)return -1;
        g=nullptr;
    }
    compact75::trials=flags;
    return 0;
}
'''
p.write_text(s)
