"""Generate isolated MTP ablations, selectable on graph recapture."""
from pathlib import Path
import os
root=Path(__file__).resolve().parents[2]
src=root/'decode/draft.cu'
s=src.read_text()
dst=Path(os.environ.get("TURIMPER_STATE",Path.home()/'.local/state/nemo75'))/'sprint/probe/decode/draft.cu'
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
patch("static int common = 0;", """static int common = 0;
static int fixed_count=8192, exact=0, prefix=8192;
static float prior=4.f, hist=6.f;
extern "C" int settings(int fixed,int width,int precise,float pr,float history){
    fixed_count=fixed;prefix=width;exact=precise;prior=pr;hist=history;
    return 0;
}
__global__ void gap(const float *bests,const int *tags,int count,float *top,const int *winner,const float *s0,const float *s1,int pivot) {
    __shared__ int block;
    __shared__ float local[8];
    int t=threadIdx.x;
    float other=-INFINITY;
    for(int i=t;i<count;i+=256) {
        if(tags[i]==*winner) block=i;
        else other=fmaxf(other,bests[i]);
    }
    __syncthreads();
    auto scores=block<pivot?s0+block*512:s1+(block-pivot)*512;
    int hits=0;
    for(int i=t;i<512;i+=256) {
        float v=scores[i];
        if(v!=*top) other=fmaxf(other,v);
        else ++hits;
    }
    if(__syncthreads_count(hits)>1||__syncthreads_count(hits>1)) other=*top;
    for(int k=16;k;k/=2) other=fmaxf(other,__shfl_xor_sync(~0u,other,k));
    if(!(t&31)) local[t>>5]=other;
    __syncthreads();
    if(t<32){
        other=t<8?local[t]:-INFINITY;
        for(int k=16;k;k/=2) other=fmaxf(other,__shfl_xor_sync(~0u,other,k));
        if(!t)*top-=other;
    }
}
static int left(){return mode==2?prefix:mode*4096;}
""")
patch("int n = mode ? mode * 4096 + (d ? 0 : common) : V / 2;", "int n=mode?(d?mode*4096:left()+common):V/2;")
patch("(mode * 4096 + common) / 512","(left()+common)/512")
patch("mode * 16 + common / 512","mode * 8 + (left()+common)/512")
patch("? 8192 : 0;", "? fixed_count : 0;")
patch("template <int width> static void shortlist_pair", "template <int width,int second=width> static void shortlist_pair")
patch("shortlist<width>\n        <<<width / 128","shortlist<second>\n        <<<second / 128")
s=s.replace("hints, 4.f, 6.f","hints, prior, hist")
patch("else if (common && mode == 2)\n            shortlist_pair<8192>(u);", """else if (mode == 2) {
            if(prefix==2048)shortlist_pair<2048,8192>(u);
            else if(prefix==4096)shortlist_pair<4096,8192>(u);
            else shortlist_pair<8192>(u);
        }""")
patch("        margin<<<", """        if(exact) gap<<<1,256,0,main>>>(u->best,u->winners,size,a.result+j,a.tokens+j+1,p[0]->scores,p[1]->scores,mode?(left()+common)/512:256);
        else margin<<<""")
dst.write_text(s)
