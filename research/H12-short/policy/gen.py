from pathlib import Path
import hashlib,shutil
root=Path(__file__).parent.resolve()
orig=root.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H10-lab-1215/draft'
assert hashlib.sha256((orig/'tree7.so').read_bytes()).hexdigest()=='60367c246c1b851169633609cb95c4bd7fb21f1b057ee869b267b7992335c228'
for name in ['h10state.inc','h10feedback.inc','parameters.inc']:
    shutil.copyfile(orig/name,root/name)
base=(orig/'tree7.cu').read_text()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
header='__global__ void build(Node *tree,const int *ids,const float *score,const float *unary,int *draft) {'
start=base.index('        if(i<16){',base.index(header))
end=base.index('        __syncthreads();',start)
score=base[start:end]
def alter(s,edge,inject):
    s=once(s,'inject*z-4.f','('+inject+'?1.05f:inject)*z-4.f')
    s=once(s,'l=fmaf(ctl.table[57+2*branch],r,l);','float er=ctl.table[57+2*branch]; if('+edge+' && !branch)er-=.05f;\n                l=fmaf(er,r,l);')
    return s
fast_score=alter(once(score,'frontier[u*16+i]=','own='),'mod_edge','mod_inject')
fast=once((root/'fast12.cuh').read_text(),'        /*SCORE*/',fast_score)
legacy=alter(base,'arm==8','arm==8')
merged=once(legacy,header,fast+'\n'+header+'''
    int arm=(ctl.mode==3 && !ctl.diag)?variant12:0;
    if(arm>=1 && arm<=7){
        if(threadIdx.x<32)build12(tree,ids,score,unary,draft,arm);
        return;
    }''')
merged=once(merged,'num[i/16]<width?', 'num[i/16]<(arm>=8?7:width)?')
merged=once(merged,'stats[7+max_width]++;','stats[7+min(max_width,4)]++; // bucket 4 includes widths 4..7, no overlap with count bins.')
(root/'tree12.cu').write_text(merged)
