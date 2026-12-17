from pathlib import Path
import hashlib
here=Path(__file__).parent.resolve()
r=here.parents[2]/'qwen4-fp8-sm75-tp2'/'mixed75/kernels'
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
header=r'''
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
template<int Mode>
__device__ __forceinline__ uint4 load_weight(const unsigned* p) {
    uint4 a;
    if constexpr(Mode==2 || Mode==3 || Mode==5 || Mode==9){
        asm("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else if constexpr(Mode==4){
        asm("ld.global.L1::evict_first.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else if constexpr(Mode==8){
        asm("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else{
        a=*reinterpret_cast<const uint4*>(p);
    }
    return a;
}
template<int Mode>
__device__ __forceinline__ unsigned load_input(const unsigned* p){
    unsigned a;
    if constexpr(Mode==1 || Mode==3 || Mode==4 || Mode==5 || Mode==8 || Mode==9)
        asm("ld.global.L1::evict_last.u32 %0,[%1];":"=r"(a):"l"(p));
    else a=*p;
    return a;
}
template<int Mode>
__device__ __forceinline__ uint4 load_scales(const unsigned short *p){
    uint4 a;
    if constexpr(Mode==5)
        asm("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    else a=*reinterpret_cast<const uint4*>(p);
    return a;
}
__device__ __forceinline__ void weave(unsigned &a,unsigned &b,int lane){
    unsigned spill=(lane&1)?a:b;
    unsigned pulled=__shfl_xor_sync(0xffffffff,spill,1);
    a=(lane&1)?pulled:a;
    b=(lane&1)?b:pulled;
}
template<int Mode>
__device__ __forceinline__ void read8(const unsigned* base,int lane,uint4 &a,uint4 &b){
    // Adjacent lanes cooperate. The second load uses the other half of a 64B stripe.
    if constexpr(Mode==6 || Mode==7 || Mode==8 || Mode==9){
        auto p=base+((lane&~1)*8+(lane&1)*4);
        a=load_weight<Mode>(p);
        b=load_weight<Mode>(p+8);
        weave(a.x,b.x,lane);weave(a.y,b.y,lane);weave(a.z,b.z,lane);weave(a.w,b.w,lane);
    }else{
        auto p=base+lane*8;
        a=load_weight<Mode>(p);
        b=load_weight<Mode>(p+4);
    }
}
'''
def body(s,left):
    nv='FP4' if left else 'NV'; name='compute' if left else 'down'
    sm='1024' if left else '4096';lg='2048' if left else '8192';sx='512' if left else '2048'
    addr='g*1024+' if left else ''
    s=once(s,f'template<bool {nv}, int S>' if left else f'template<bool {nv},int S>',f'template<bool {nv},int S,int Mode>')
    s=once(s,f'U x0=X[{addr}j*8+pair],x1=X[{addr}j*8+pair+4];',f'U x0=load_input<Mode>(X+{addr}j*8+pair),x1=load_input<Mode>(X+{addr}j*8+pair+4);')
    s=once(s,f'uint4 q=*reinterpret_cast<const uint4*>(W+j*{sm}+lane*4);',f'uint4 q=load_weight<Mode>(W+j*{sm}+lane*4);')
    s=once(s,f'''auto q=reinterpret_cast<const uint4*>(W+j*{lg}+lane*8);
     uint4 a=q[0],b=q[1];''',f'uint4 a,b;read8<Mode>(W+j*{lg},lane,a,b);')
    s=once(s,f'bs=*reinterpret_cast<const uint4*>(scale+(j>>3)*{sx}+g*8);',f'bs=load_scales<Mode>(scale+(j>>3)*{sx}+g*8);')
    s=once(s,'template<int S>' if left else 'template<int WARP,int S>','template<int S,int Mode>' if left else 'template<int WARP,int S,int Mode>')
    for flag in ('true','false'):
        s=once(s,f'{name}<{flag},S>',f'{name}<{flag},S,Mode>')
    return s
def gen():
    mix=(r/'mix13.cu').read_text();down=(r/'w2.cu').read_text()
    a=body(mix[:mix.index('extern "C" int prepare13')],True)
    b=body(down[down.index('// A row'):down.index('// Keep the two original')],False)
    sig=mix[mix.index('extern "C" int w13'):mix.index(' #define RUN')].replace('w13(','w13x(')
    siga=down[down.index('extern "C" int w2'):down.index(' #define DOWN')].replace('w2(','w2x(')
    cfg=[0,1,2,3,4,5,6,8,9]
    run=sig+' switch(split){\n'+''.join(f' case {j+1}: mix13<4,{j}><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;\n' for j in cfg)
    tail=' default:return cudaErrorInvalidValue;\n }\n return cudaPeekAtLastError();\n}\n'
    run2=siga+' switch(which){\n'+''.join(f' case {j+1}:mix2<2,1,{j}><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;\n' for j in cfg)
    return header+a+b+run+tail+run2+tail
if __name__=='__main__':
    for p in (r/'mix13.cu',r/'w2.cu'):print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
    (here/'mem.cu').write_text(gen())
