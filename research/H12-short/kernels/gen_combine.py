from pathlib import Path
import hashlib
def variants():
    for f in (2,4):
        for warp in (8,16,24,32):
            for layout in (0,1):
                for roll in (0,1):
                    yield 10000*f+100*warp+10*layout+roll,f,warp,layout,roll
a=Path('narrow.cu').read_text()
a=a[:a.index('template<bool Gate,int F,int Kind,int WARP,int Unroll,int Mode>')]
a+=r'''
template<int F,int Warps,int Wide,int Shift>
__global__ void __launch_bounds__(Warps*32) grouped2(const Task* __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U* X,const U* W8,const unsigned short *s8,
 const U*W4,const unsigned short *s4,const float*g,const float*prob,half* output,half* audit){
 constexpr int THREADS=32*Warps;
 constexpr int L=4/F,N=64/F,H=8/F;
 using Elem=typename std::conditional<Wide,float,half>::type;
 __shared__ Elem values[64][N];
 const int t=threadIdx.x,lane=t&31,warp=t>>5;
 const int n64=blockIdx.x/F,sub=blockIdx.x%F;
 const int total=*count,phase=Shift?((total*(blockIdx.x&31))>>5):0;
 Tile<F,0> tile(sub,lane);
 #pragma unroll 1
 for(int q=warp;q<total;q+=Warps){
    const int start=q+phase;
    const int index=start>=total?start-total:start;
    const Task a=tasks[index];
    const int row=lane>>2;
    U mask=((row<4?a.lo:a.hi)>>(8*(row&3)))&255;
    int r=mask?row*8+__ffs(mask)-1:a.first;
    float c[L][4]={};
    const int f=a.local4;
    if(f>=0){
        project<true,false,F,0,4,5>(W4+f*65536+n64*128,
                    s4+f*16384+n64*32,X+r*128,0,tile,c);
    }else{
        const int e=mapped[a.first]+off;
        project<false,false,F,0,4,5>(W8+e*131072+n64*256,
                    s8+e*4096+n64*64,X+r*128,0,tile,c);
    }
    const U bits=((lane&3)<2?a.lo:a.hi)>>(16*(lane&1));
    #pragma unroll
    for(int z=0;z<2;z++){
      U sel=(bits>>(z*8))&255;
      while(sel){
        int dst=((lane&3)*2+z)*8+__ffs(sel)-1;
        float alpha=f>=0?g[f]*prob[dst]:1.f;
        #pragma unroll
        for(int j=0;j<L;j++){
           const int p=tile.prev_g%H + (tile.start+j)*2*H;
           half x=__float2half_rn(c[j][z]*alpha);
           half y=__float2half_rn(c[j][2+z]*alpha);
           if constexpr(Wide){
              values[dst][p]=__half2float(x);
              values[dst][p+H]=__half2float(y);
           }else{
              values[dst][p]=x;
              values[dst][p+H]=y;
           }
           if(audit){
              int i=dst*2048+n64*64+tile.out+16*j;
              audit[i]=x;
              audit[i+8]=y;
           }
        }
        sel&=sel-1;
      }
    }
 }
 __syncthreads();
 if(t<N*8){
   int row=t/N,col=t%N;
   uint2 m=reinterpret_cast<const uint2*>(count+2)[row>>2];
   unsigned keep=m.x>>(8*(row&3));
   unsigned nv=m.y>>(8*(row&3));
   float a=0,b=0;
   #pragma unroll
   for(int j=0;j<8;j++){
     int r=row*8+j;
     if(keep&(1u<<j)){
       float f;
       if constexpr(Wide)f=values[r][col];
       else f=__half2float(values[r][col]);
       if(nv&(1u<<j))b=__fadd_rn(b,f);
       else a=__fmaf_rn(f,prob[r],a);
     }
   }
   int feature=n64*64 + sub*H + (col/H)*8 + col%H;
   output[row*2048+feature]=__hadd(__float2half_rn(a),__float2half_rn(b));
 }
}
extern "C" int grouped_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 const float*prob,half*output,half*audit,int key,cudaStream_t stream){
#define GROUP(k,f,w,l,p) case k:grouped2<f,w,l,p><<<32*f,32*w,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit);break
 switch(key){
'''
a='#include <type_traits>\n'+a
for args in variants():a+='    GROUP('+','.join(map(str,args))+');\n'
a+=r'''    default:return cudaErrorInvalidValue;
 }
#undef GROUP
 return cudaPeekAtLastError();
}
'''
if __name__=='__main__':
    Path('combine.cu').write_text(a)
    print(hashlib.sha256(a.encode()).hexdigest())
