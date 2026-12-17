from pathlib import Path
import os,shutil
src=Path(os.environ['eng10'])
dst=Path(os.environ['eng'])
h=Path(__file__).resolve().parent
assert dst!=src and dst.name.startswith('tp2-H11-')
def patch(name,*pairs):
    a=src/name
    b=dst/name
    s=a.read_text()
    for x,y in pairs:
        assert s.count(x)==1,(x,s.count(x))
        s=s.replace(x,y)
    compile(s,name,'exec')
    assert not b.samefile(a)
    b.write_text(s)

shutil.copyfile(h/'resident.py',dst/'resident.py')
patch('rev2/k7_routes.py',('from cache_pool import Pool','from resident import Pool'),('from prepool import Prepool','from resident import Prepool'),('        pool.prefill.pop(borrow.index)\n',''))
patch('mixed.py',('joint_lib.prepare_joint.argtypes=[P]*7','joint_lib.prepare_joint.argtypes=[P]*8'),
      ('stats[1,l].data_ptr(),backup,stream()', 'stats[1,l].data_ptr(),routes.pool.inv[l].data_ptr(),backup,stream()'))
s=(src/'borrow.py').read_text()
x=s[s.index('    from cache_pool import stream,check'):s.index('    self.extra=dict')]
patch('borrow.py',(x,''),('    self.slice=self.head.view(-1);self.back=self.pin.view(-1)','    self.slice=self.head.view(-1)[self.begin//2:];self.back=self.pin.view(-1)[self.begin//2:]'),('        self.pool.prefill.pop(self.index)\n',''))
patch('serve.py',('3770000000','3650000000'),('546816','532224'))
(dst/'limit').write_text('532224\n')
s=(Path(os.environ['b'])/'mixed75/h/h5/route75.cu').read_text()
s=s.replace('int *stats,int fallback','int *stats,const int *inv,int fallback').replace('tasks,n,stats,fallback);','tasks,n,stats,inv,fallback);')
k='logical[t]=(e>=256 || fmt[e]>=0)?(first==256?fallback:first):(int)e;'
assert s.count(k)==1
s=s.replace(k,'logical[t]=inv[(e>=256 || fmt[e]>=0)?(first==256?fallback:first):(int)e];')
s+="""
__global__ void fixed_index(const int* inv,int* ids,int n){
  for(int i=threadIdx.x;i<n;i+=blockDim.x){
    unsigned e=(unsigned)ids[i];
    if(e<256)ids[i]=inv[e];
  }
}
extern "C" int static_index(const int* inv,int* ids,int n,cudaStream_t stream){
  fixed_index<<<1,256,0,stream>>>(inv,ids,n);
  return cudaPeekAtLastError();
}
"""
(h/'route75.cu').write_text(s)
