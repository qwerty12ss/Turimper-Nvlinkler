from pathlib import Path
import hashlib
def variants(side):
    assert side in (13,2)
    for k in (1,3,4,8,5,7,9,12,13,15,16,17,20,21,28,29,31):
        yield (310000 if side==13 else 320000)+k*10+4,k,4
    for d in (2,8):
        for k in (5,13,21,29):
            yield (310000 if side==13 else 320000)+k*10+d,k,d
def once(src,a,b,n=1):
    assert src.count(a)==n,(a,src.count(a))
    return src.replace(a,b)
def clean(src):return '\n'.join(x for x in src.splitlines() if not x.startswith('#include'))+'\n'
def convert(src):
    src=once(src,'U s0=twice((b&255)<<7),s1=twice(((b>>16)&255)<<7);',
                 'U s0=wordops::nvscale<0,Config>(b),s1=wordops::nvscale<1,Config>(b);')
    src=once(src,'U s0=twice(sc),s1=twice(sc>>16);',
                 'U s0=wordops::fp8scale<0,Config>(sc),s1=wordops::fp8scale<1,Config>(sc);')
    for var,scale in [('u','s0'),('v','s1')]:
        for high,shift in enumerate(('<<8','')):
            src=once(src,'de8('+var+shift+','+scale+')',f'mulh(wordops::raw<{high},Config>({var}),{scale})')
    return src
def make():
    m=Path('merge.cu').read_text();g=Path('combine.cu').read_text()
    h=m[:m.index('template<int M>\n__global__ void audit_silu')]+m[m.index('__device__ __forceinline__ float4 plus4'):m.index('template<int M,int Lay,int Filter>\n__global__ void __launch_bounds__')]
    h=convert(h)
    h=once(h,'template<bool FP4,int S,int Mode,int Act>','template<bool FP4,int S,int Mode,int Act,int Config,int Unroll>')
    h=once(h,'#pragma unroll 4\n for(int j=grp','#pragma unroll Unroll\n for(int j=grp')
    h=once(h,'template<int M,int Lay,int Filter>','template<int M,int Lay,int Filter,int Config,int Unroll>')
    h=once(h,'__global__ void merge13(', '__global__ void words13(')
    h=once(h,'S,Mode,Act>(', 'S,Mode,Act,Config,Unroll>(',2)
    h=once(h,'if((j&7)==grp)bs=load_scales<Mode>(scale+(j>>3)*512+g*8);',r'''if((j&7)==grp){
       bs=load_scales<Mode>(scale+(j>>3)*512+g*8);
       if constexpr(Config&16){
          bs.x=mulh(bs.x,0x5c005c00u);bs.y=mulh(bs.y,0x5c005c00u);
          bs.z=mulh(bs.z,0x5c005c00u);bs.w=mulh(bs.w,0x5c005c00u);
       }
     }''')
    h=once(h,'U sc=mulh(scales[i],','U sc=(Config&16)?scales[i]:mulh(scales[i],')
    h+=r'''
extern "C" int word13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,c,d) case k:words13<0,0,0,c,d><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
'''
    h+=''.join(f'  PICK({k},{c},{d});\n' for k,c,d in variants(13))
    h+=r''' default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
'''
    q=convert(g[:g.index('extern "C" int grouped_call')])
    q=once(q,'template<bool NV,bool Gate,int F,int Kind,int Unroll,int Mode>','template<bool NV,bool Gate,int F,int Kind,int Unroll,int Mode,int Config>')
    q=once(q,'template<int F,int Warps,int Wide,int Shift>','template<int F,int Warps,int Wide,int Shift,int Config,int Unroll>')
    q=once(q,'__global__ void __launch_bounds__(Warps*32) grouped2(', '__global__ void __launch_bounds__(Warps*32,2) words2(')
    q=once(q,'false,F,0,4,5>(', 'false,F,0,Unroll,5,Config>(',2)
    q=once(q,'          bs.y=0;','          bs.y=0;\n          if constexpr(Config&16)bs.x=mulh(bs.x,0x5c005c00u);')
    q=once(q,'U sc=mulh(i==0?bs.x:bs.y,','U sc=(Config&16)?bs.x:mulh(i==0?bs.x:bs.y,')
    q+=r'''
extern "C" int word2_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 const float*prob,half*output,half*audit,int key,cudaStream_t stream){
#define PICK(k,c,d) case k:words2<4,16,1,0,c,d><<<128,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit);break
 switch(key){
'''
    q+=''.join(f'  PICK({k},{c},{d});\n' for k,c,d in variants(2))
    q+=r''' default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
'''
    return ('#include <cuda_fp16.h>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#include <type_traits>\n'
            '#include "wordops.cuh"\nnamespace w13{\n'+clean(h)+'}\nnamespace w2{\n'+clean(q)+'}\n')
if __name__=='__main__':
    text=make();Path('words.cu').write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())
