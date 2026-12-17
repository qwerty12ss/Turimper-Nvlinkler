from pathlib import Path
import hashlib
from gen_words import once

def variants():
    for layout in (0,1,2,3):
        for shared in (0,1):
            for mode in (2,5):
                for config in (0,13,29):
                    for unroll in (2,4,8):
                        if unroll!=4 and not (layout in (0,2) and shared==0 and mode==2 and config in (13,29)):continue
                        key=500000+layout*10000+shared*1000+(mode==5)*500+config*10+unroll
                        yield key,layout,shared,mode,config,unroll

def make():
    m=Path('words.cu').read_text()
    h=m[:m.index('extern "C" int word13_call')]
    h=once(h,'template<bool FP4,int S,int Mode,int Act,int Config,int Unroll>',r'''
template<int Layout>
struct Position{
    static constexpr int delta=Layout&1?1:4;
    int lower,bank;
    __device__ __forceinline__ Position(int g){
        bank=Layout&2?g>>2:g&1;
        lower=(Layout&2?g&3:g>>1)*(Layout&1?2:1);
    }
    __device__ __forceinline__ int group(int i)const{return lower+(i>>1)*delta;}
    __device__ __forceinline__ int segment(int i)const{return 2*bank+(i&1);}
};
template<int Mode>
__device__ __forceinline__ uint2 read_scale_pair(const unsigned short *p){
    if constexpr(Mode==5){
        uint2 v;
        asm("ld.global.L1::evict_last.v2.u32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"l"(p));
        return v;
    }else return *reinterpret_cast<const uint2*>(p);
}
template<bool FP4,int S,int Mode,int Act,int Config,int Unroll,int Layout>''')
    h=once(h,'uint4 a,b;read8<Mode>(W+j*2048,lane,a,b);',r'''Position<Layout> p(g);
     const U *q=W+j*2048+(p.lower*4+pair)*8+p.bank*4;
     uint4 a=load_weight<Mode>(q);
     uint4 b=load_weight<Mode>(q+p.delta*32);''')
    h=once(h,'bs=load_scales<Mode>(scale+(j>>3)*512+g*8);',r'''const unsigned short *s=scale+(j>>3)*512+p.lower*8+p.bank*4;
       uint2 sa=read_scale_pair<Mode>(s);
       uint2 sb=read_scale_pair<Mode>(s+p.delta*8);
       bs=make_uint4(sa.x,sa.y,sb.x,sb.y);''')
    h=once(h,'template<int M,int Lay,int Filter,int Config,int Unroll>',
              'template<int Layout,int Shared,int Mode,int Config,int Unroll>')
    h=once(h,'__global__ void words13(', '__global__ void stripes13(')
    h=once(h,'constexpr int S=4,Mode=2,Act=1;','constexpr int S=4,Act=1,M=0,Lay=0,Filter=0;')
    h=once(h,'S,Mode,Act,Config,Unroll>(', 'S,Mode,Act,Config,Unroll,Layout>(',2)
    h=once(h,' const int base=64*(blockIdx.x%4)+part*16+lane/4;',r''' Position<Layout> ep(lane>>2);
 const int column=(!four&&!Shared)?ep.segment(part)*16+ep.group(part):part*16+lane/4;
 const int base=64*(blockIdx.x%4)+column;''')
    h=once(h,'}else buf[part][q][tid]=v;',r'''}else if constexpr(Shared){
      int whole=side*32+ep.group(q)*4+(lane&3);
      buf[part][four?q:ep.segment(q)][four?tid:whole]=v;
   }else buf[part][q][tid]=v;''')
    h+=r'''
extern "C" int stripe13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,l,s,m,c,u) case k:stripes13<l,s,m,c,u><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
'''
    h+=''.join(f'  PICK({k},{l},{s},{m},{c},{u});\n' for k,l,s,m,c,u in variants())
    h+=r''' default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
}
'''
    return h
if __name__=='__main__':
    text=make();Path('stripes.cu').write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())
