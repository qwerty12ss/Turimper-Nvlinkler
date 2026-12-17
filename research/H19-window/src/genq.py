from pathlib import Path
import os
d=Path(__file__).parent
s=(Path(os.environ['h'])/'h12/cuda/qsa/qsa12.cu').read_text()
s=s.replace('bool SPEC>','bool SPEC,int PRE,bool BEFORE>')
s=s[:s.index('    if((i0-16*warp)')]+'''
    static_assert(W==4&&QBUF&&KBUF&&REG&&SPEC);
    int left=i0-16*warp;
    const int first0=SHARD?((left/page*2+rank)*page+left%page):left;
    if(left>=stride || first0>=past)return;
    const int first=first0+16*warp;
    const half* a=k+(int64_t)table[first0/page]*kb+((first0%page)+16*warp)*128;
    __shared__ __align__(32) half qs[32*136];
    __shared__ __align__(32) half storage[16*136*W];
    half* buf=storage+16*136*warp;
    uint4 reg[8];
    if constexpr(BEFORE){
        #pragma unroll
        for(int i=0;i<PRE;i++)reg[i]=*reinterpret_cast<const uint4*>(a+8*(lane+32*i));
    }
    #pragma unroll
    for(int u=threadIdx.x;u<32*16;u+=W*32)
        *reinterpret_cast<uint4*>(qs+(u/16)*136+8*(u%16))=*reinterpret_cast<const uint4*>(q+(u/16)*qh+8*(u%16));
    if constexpr(!BEFORE){
        #pragma unroll
        for(int i=0;i<PRE;i++)reg[i]=*reinterpret_cast<const uint4*>(a+8*(lane+32*i));
    }
    __syncthreads();q=qs;qh=136;qr=4*qh;
    if(i0>=stride || first>=past)return;
    #pragma unroll
    for(int i=0;i<8;i++){
        int z=lane+32*i;
        uint4 w=(i<PRE)?reg[i]:*reinterpret_cast<const uint4*>(a+8*z);
        *reinterpret_cast<uint4*>(buf+(z/16)*136+(z%16)*8)=w;
    }
    __syncwarp();a=buf;
''' + s[s.index('    wm::fragment<wm::accumulator'):]
line=next(x for x in s.splitlines() if x.startswith('case 19:'))
s=s[:s.index('case 0:')]
for i,(p,b) in enumerate([(0,0),(2,0),(2,1),(4,0),(4,1),(8,0),(8,1)]):
 s+=line.replace('case 19:',f'case {i}:').replace(',4,1,1,1,1>',f',4,1,1,1,1,{p},{b}>')+'\n'
s+='''default:return -1;
 }
 return cudaPeekAtLastError();
}
'''
(d/'qsa.cu').write_text(s.replace('score11','score19'))
