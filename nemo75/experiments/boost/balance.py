"""Generate a draft-only head transport experiment and exact tie tests."""
from pathlib import Path
import os,shutil
root=Path(__file__).resolve().parents[2]
dst=Path(os.environ.get('TURIMPER_STATE',Path.home()/'.local/state/nemo75'))/'sprint/next/decode/draft.cu'
s=(root/'decode/draft.cu').read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('static int common = 0;', '''static int common = 0;
static int split = 0;
static int candidate_count = 8192;
static float prior = 4.f, history_bias=6.f;
static half *fixed_copy;
extern "C" int balance(int extra,int width,float a,float b) {
    split=extra;candidate_count=width;prior=a;history_bias=b;
    return 0;
}
__global__ void fixed_pair(int *first,int *other,int shared) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<8192-shared)first[i]=i;
    else other[i+shared-8192]=i-V/2;
}
''')
replace('const int *ids, float *scores) {','const int *ids, float *scores, const half *mirror=nullptr,int shared=0) {')
replace('    int row = ids ? ids[r] : r;','''    int row = ids ? ids[r] : r;
    if(row<0){ w=mirror; row+=V/2-8192+shared; }''')
replace('    int n = mode ? mode * 4096 + (d ? 0 : common) : V / 2;', '''    int n = mode ? (d?candidate_count+split:mode*4096+common-split) : V / 2;''')
replace('head<true><<<n / 4, 128, 0, s>>>(w, u->h, mode ? u->ids : nullptr, u->scores);','head<true><<<n / 4, 128, 0, s>>>(w,u->h,mode?u->ids:nullptr,u->scores,fixed_copy,split);')
replace('(mode * 4096 + common) / 512','(mode * 4096 + common - split) / 512')
replace('template <int width> static void shortlist_pair','template <int width,int upper=width> static void shortlist_pair')
replace('u->ids + common, 0, common,','u->ids + common - split, 0, common,')
replace('    shortlist<width>\n        <<<width / 128, 128, 0, main>>>(a.logits, &u->cmd, p[1]->ids,','    shortlist<upper>\n        <<<upper / 128, 128, 0, main>>>(a.logits, &u->cmd, p[1]->ids+split,')
s=s.replace('hints, 4.f, 6.f','hints, prior, history_bias')
replace('        if (common)\n            fixed_ids<<<common / 256, 256, 0, main>>>(u->ids);','''        if(common)fixed_pair<<<common/256,256,0,main>>>(u->ids,p[1]->ids,split);''')
replace('        else if (common && mode == 2)\n            shortlist_pair<8192>(u);','''        else if (common && mode == 2) {
            if(candidate_count==16384)shortlist_pair<8192,16384>(u);
            else if(candidate_count==4096)shortlist_pair<8192,4096>(u);
            else shortlist_pair<8192>(u);
        }''')
replace('mode * 16 + common / 512','mode * 8 + (candidate_count+common) / 512')
replace('        mode = reduce_vocab;', '''        mode = reduce_vocab;
        if(!hints || !packed_head || mode!=2 || (split!=0&&split!=4096&&split!=6144))
            throw std::runtime_error("invalid lab mode");
        if(split){
            CK(cudaSetDevice(1));
            constexpr int bytes = D*13/8;
            if(!fixed_copy)CK(cudaMalloc(&fixed_copy,6144*bytes));
            CK(cudaMemcpyPeer(fixed_copy,1,reinterpret_cast<const U*>(a.head0)+(8192-split)*bytes,0,split*bytes));
        }''')
dst.write_text(s)
