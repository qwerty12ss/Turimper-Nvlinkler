from pathlib import Path
import sys
scratch=Path(sys.argv[1])
if 'bind_mirrors(' in (scratch/'decode/multi.cuh').read_text():
    p=scratch/'decode/multi.cuh'
    probe=Path('experiments/long/peer_score.cuh').read_text()
    legacy=probe[probe.index('extern "C" int add_mirror('):probe.index('template<int W> __global__ void fetch_query')]
    p.write_text(p.read_text()+'\n'+legacy)
    sys.exit(0)
p=scratch/'decode/multiscore.cuh'
s=p.read_text().replace('template<int W,int lanes=16>','template<int W,int lanes=16,int side=0>')
s=s.replace('float* scores,int stride){','float* scores,int stride,int cut=0){')
s=s.replace('const int n=*pos+W;', 'const int n=side==2?cut+W:*pos+W;\n    const int end=side==2?cut:n;')
s=s.replace('for(int r=(blockIdx','for(int r=(side==1?cut:0)+(blockIdx').replace('/lanes;r<n;', '/lanes;r<end;')
assert 'r<end' in s
p.write_text(s)
p=scratch/'decode/multi.cuh'
s=p.read_text()
a=s.index('template<int W>\nstatic void apply_multi')
s=s[:a]+Path('experiments/long/peer_score.cuh').read_text()+s[a:]
s=s.replace('cudaStream_t s,int mode){','cudaStream_t s,int mode,int layer){')
s=s.replace('if(mode==2)many_query::score<W><<<256,128,0,s>>>(u->q,u->kw,a.table,p->pos,u->scores,262144);','if(mode==2)distributed<W>(u,a.table,p->pos,d,layer);')
assert 'distributed<W>' in s
p.write_text(s)
p=scratch/'decode/window.cuh'
s=p.read_text().replace('apply_multi<W>(e.index,w,d,s,short_ctx);','apply_multi<W>(e.index,w,d,s,short_ctx,&e-layers.data());')
p.write_text(s)
