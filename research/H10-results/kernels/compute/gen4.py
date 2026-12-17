"""Generate SM75 H10 variants using the exact base sources. CPU only."""
from pathlib import Path
import hashlib

HERE=Path(__file__).resolve().parent
P=HERE.parent.parent
ROOT=P.parents[2]
SRC=ROOT/'qwen4-fp8-sm75-tp2'/'mixed75'
OUT=HERE/'src4'
OUT.mkdir(exist_ok=True)
def change(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def save(name,code):
    (OUT/(name+'.cu')).write_text(code)

def route():
    # Keep logical / original ID arrays, cache slot selection and stats identical.
    q=(SRC/'h/h5/route75.cu').read_text()
    q=change(q,'counts[8];','counts[8], cnt8[8];')
    q=change(q,'counts[w]=__popc(active);','counts[w]=__popc(active);cnt8[w]=__popc(fp8);')
    start=q.index('  int idx=__popc')
    end=q.index('  if(lo|hi)tasks',start)
    q=q[:start]+'''  int n8=0,n4=0;
  unsigned prior=(1u<<lane)-1;
  int i8=__popc(fp8&prior),i4=__popc((active^fp8)&prior);
  #pragma unroll
  for(int j=0;j<8;j++){
    int c8=cnt8[j],c4=counts[j]-c8;
    n8+=c8;n4+=c4;
    if(j<w){i8+=c8;i4+=c4;}
  }
  if(t==255)*n=n8+n4;
  int idx=REORDER;
'''+q[end:]
    save('heavy',change(q,'REORDER','f<0?i8:n8+i4'))
    # 3 FP8, 1 NVFP4 stripes, any surplus is contiguous at the end.
    save('stripe', change(q,'REORDER','f<0?i8+min(i8/3,n4):i4+min((i4+1)*3,n8)'))
    for n8 in range(65):
        for n4 in range(65-n8):
            idx=[i+min(i//3,n4) for i in range(n8)]+[i+min((i+1)*3,n8) for i in range(n4)]
            assert sorted(idx)==list(range(n8+n4))

def sparse(q, broadcast):
    if broadcast:
        q=change(q,'const U* __restrict__ X,float (&c)[4][4])','const U* __restrict__ X,float (&c)[4][4],int singleRow)')
        q=change(q,'U x0=X[g*1024+j*8+pair],x1=X[g*1024+j*8+pair+4];',
                 'int row=singleRow<0?g:singleRow;U x0=X[row*1024+j*8+pair],x1=X[row*1024+j*8+pair+4];')
        assert q.count(',X,c);')==2
        q=q.replace(',X,c);',',X,c,single?task.first>>3:-1);')
    q=change(q,'int f=task.local4;','int f=task.local4;bool single=__popc(task.lo)+__popc(task.hi)==1;')
    return change(q,'   __shared__ float4 buf[S-1][4][64];','''   __shared__ float4 buf[S-1][4][64];
   // CTA-uniform branch AFTER all MMA. Reuse 1536 bytes of the normal 12 KiB buffer.
   if(single) {
     float2 *small=reinterpret_cast<float2*>(buf);
     int slot=task.first,row=slot>>3,z=row&1;
     bool keep=(lane&3)==(row>>1);
     int ix=(tid>>5)*32+(lane>>2);
     if(part && keep){
       #pragma unroll
       for(int j=0;j<4;j++)small[(part-1)*64+ix+j*8]=make_float2(c[j][z],c[j][2+z]);
     }
     __syncthreads();
     if(!part && keep){
       #pragma unroll
       for(int j=0;j<4;j++){
         float lo=c[j][z],hi=c[j][2+z];
         #pragma unroll
         for(int p=0;p<S-1;p++){
           float2 x=small[p*64+ix+j*8];
           lo+=x.x;hi+=x.y;
         }
         int idx=slot*512+n64*64+(lane>>2)+16*j;
         y8[idx]=__float2half_rn(lo*alpha);
         y8[idx+8]=__float2half_rn(hi*alpha);
       }
     }
     return;
   }''')

def ahead(q, stride, last, flag, unroll):
    # Preload next pair of uint4 into independent registers. K order remains fixed.
    q=change(q,' uint4 bs;\n #pragma unroll 4', f''' uint4 bs, aheadA, aheadB;
 if constexpr(!{flag}){{
   auto init=reinterpret_cast<const uint4*>(W+grp*{stride}+lane*8);
   aheadA=init[0];aheadB=init[1];
 }}
 #pragma unroll {unroll}''')
    return change(q,f'''     auto q=reinterpret_cast<const uint4*>(W+j*{stride}+lane*8);
     uint4 a=q[0],b=q[1];''',f'''     uint4 a=aheadA,b=aheadB;
     if(j+S<{last}){{
       auto nxt=reinterpret_cast<const uint4*>(W+(j+S)*{stride}+lane*8);
       aheadA=nxt[0];aheadB=nxt[1];
     }}''')

def generate():
    route()
    mix=(SRC/'kernels/mix13.cu').read_text()
    down=(SRC/'kernels/w2.cu').read_text()
    # Restrict to public H9 specialization. Preserve fallback symbols for other invocations.
    for name,left,right in [
        ('single',sparse(mix,False),down),('bcast',sparse(mix,True),down),
        ('ahead',ahead(mix,2048,128,'FP4',4),ahead(down,8192,16,'NV',4)),
        ('ahead2',ahead(mix,2048,128,'FP4',2),ahead(down,8192,16,'NV',2))]:
        save(name,change(right,'#include "mix13.cu"',left))
    for src in (SRC/'h/h5/route75.cu',SRC/'kernels/mix13.cu',SRC/'kernels/w2.cu'):
        print(src.name,hashlib.sha256(src.read_bytes()).hexdigest())

if __name__=='__main__':generate()
