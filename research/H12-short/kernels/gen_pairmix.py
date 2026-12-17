from pathlib import Path
import hashlib
def variants():
    for pack in (0,1,2):
        for skip in (0,1):
            for depth in (2,4,8):
                for mode in (2,5):
                    if (pack,skip,depth,mode)==(2,0,8,2):continue  # ptxas spilled 4 bytes in this one
                    yield 110000+1000*pack+100*skip+10*depth+mode,pack,skip,depth,mode
def once(txt,src,dst):
    assert txt.count(src)==1,src
    return txt.replace(src,dst)
def body(s):
    return '\n'.join(x for x in s.splitlines() if not x.startswith('#include'))+'\n'
def make():
    m=Path('merge.cu').read_text();g=Path('combine.cu').read_text()
    h=m[:m.index('template<int M>\n__global__ void audit_silu')]+m[m.index('__device__ __forceinline__ float4 plus4'):m.index('template<int M,int Lay,int Filter>\n__global__ void __launch_bounds__')]
    h=once(h,'template<int M>\n__device__ __forceinline__ void finish','template<int M,int Pack>\n__device__ __forceinline__ void finish')
    h=once(h,' act[row*256+col]=exact_activation<M>(gate,up,table);',r''' const int route=(col>>1)&3, hi=(col>>3)&1, e=col&1;
 const int dst=(col&~(Pack*16-1)) + route*(4*Pack) + ((col>>4)&(Pack-1))*4 + 2*hi + e;
 act[row*256+dst]=exact_activation<M>(gate,up,table);''')
    h=once(h,'template<int M,int Lay,int Filter>','template<int M,int Lay,int Filter,int Pack>')
    h=h.replace('finish<M>','finish<M,Pack>')
    h+=r'''
extern "C" int paired13(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,p) case k:merge13<0,0,0,p><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){PICK(110001,1);PICK(110002,2);default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
'''
    q=g[:g.index('extern "C" int grouped_call')]
    q=once(q,'template<bool NV,bool Gate,int F,int Kind,int Unroll,int Mode>','template<bool NV,bool Gate,int F,int Kind,int Unroll,int Mode,int Pack,int Skip>')
    q=once(q,'int grp,const Tile<F,Kind>& tile','int grp,bool live,const Tile<F,Kind>& tile')
    q=once(q,'  uint2 bs;','  uint2 bs;\n  uint4 next;')
    q=once(q,'    U x0=load_input<Mode>(X+j*8+pair),x1=load_input<Mode>(X+j*8+pair+4);',r'''    U x0=0,x1=0;
    if(!Skip||live){
      if constexpr(Pack==0){
          x0=load_input<Mode>(X+j*8+pair);
          x1=load_input<Mode>(X+j*8+pair+4);
      }else if constexpr(Pack==1){
          const U *p=X+j*8+pair*2;
          uint2 a;
          if constexpr(Mode==5)
             asm("ld.global.L1::evict_last.v2.u32 {%0,%1},[%2];":"=r"(a.x),"=r"(a.y):"l"(p));
          else a=*reinterpret_cast<const uint2*>(p);
          x0=a.x;x1=a.y;
      }else{
          if(!(j&1)){
             const U *p=X+(j>>1)*16+pair*4;
             if constexpr(Mode==5)
                asm("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];":
                  "=r"(next.x),"=r"(next.y),"=r"(next.z),"=r"(next.w):"l"(p));
             else next=*reinterpret_cast<const uint4*>(p);
          }
          x0=(j&1)?next.z:next.x;
          x1=(j&1)?next.w:next.y;
      }
    }''')
    q=once(q,'template<int F,int Warps,int Wide,int Shift>','template<int Pack,int Skip,int Depth,int Mode>')
    q=once(q,'__global__ void __launch_bounds__(Warps*32) grouped2','__global__ void __launch_bounds__(512,2) grouped2')
    q=once(q,' constexpr int THREADS=32*Warps;',' constexpr int F=4,Warps=16,Wide=1,Shift=0;')
    q=q.replace('false,F,0,4,5>','false,F,0,Depth,Mode,Pack,Skip>').replace('X+r*128,0,tile,c);','X+r*128,0,mask!=0,tile,c);')
    q+=r'''
extern "C" int paired2(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 const float*prob,half*output,half*audit,int key,cudaStream_t stream){
#define PICK(k,p,s,d,m) case k:grouped2<p,s,d,m><<<128,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit);break
 switch(key){
'''
    for args in variants():q+='    PICK('+','.join(map(str,args))+');\n'
    q+=r'''    default:return cudaErrorInvalidValue;
 }
#undef PICK
 return cudaPeekAtLastError();
}
'''
    src='#include <cuda_fp16.h>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#include <type_traits>\n'
    src+='namespace h13 {\n'+body(h)+'}\nnamespace h2 {\n'+body(q)+'}\n'
    return src
if __name__=='__main__':
    a=make();Path('pairmix.cu').write_text(a)
    print(hashlib.sha256(a.encode()).hexdigest())
