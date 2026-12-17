from pathlib import Path
src=Path(__file__).resolve().parent
s=(src.parents[1]/'H12-short/kernels/pairmix.cu').read_text()
a=s[:s.index('template<bool FP4,int S')]
b=s[s.index('template<int Method>'):s.index('template<int M,int Lay')]
c=s[s.index('extern "C" int paired13'):s.index('#define PICK(k,p)')]
out=a+b+'''
template<int R,int Order,int Act,int Filter>
__global__ void __launch_bounds__(256,4) narrow13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* act,half* raw,const half* table){
 constexpr int Mode=2;
 int t=threadIdx.x,lane=t&31,part=t>>6,tid=t&63,side=tid>>5;
 int idx=blockIdx.x/8;
 if(idx>=*count)return;
 Task task=tasks[idx];
 int row=lane>>2,pair=lane&3;
 int g=(blockIdx.x&1)*4+(Order==0?row/2:row%4), start=(Order==0?row%2:row/4)*2;
 int wl=g*4+pair;
 bool live=((row<4?task.lo:task.hi)>>(8*(row&3)))&255;
 if constexpr(Act==1)row=live?row:task.first>>3;
 int n64=((blockIdx.x%8)/2)+4*side;
 float c[2][4]={};
 int f=task.local4;
 bool four=f>=0;
 float alpha=four?glob[f]:1;
 int e=four?0:mapped[task.first]+off;
 const U* W=four?W4+f*131072+n64*128:W8+e*262144+n64*256;
 const unsigned short *scales=four?s4+f*32768+n64*32:s8+e*8192+n64*64;
 if(four){
    #pragma unroll R
    for(int j=part;j<128;j+=4){
        U x0=0,x1=0;
        if(Act!=2||live){
          x0=load_input<Mode>(X+row*1024+j*8+pair);
          x1=load_input<Mode>(X+row*1024+j*8+pair+4);
        }
        uint2 q; const U* p=W+j*1024+wl*4+start;
        asm("ld.global.L1::evict_first.v2.u32 {%0,%1},[%2];":"=r"(q.x),"=r"(q.y):"l"(p));
        U sc=*reinterpret_cast<const U*>(scales+j*256+g*4+start);
        #pragma unroll
        for(int i=0;i<2;++i){
          U b=sc>>(8*i);U s0=twice((b&255)<<7),s1=twice(((b>>16)&255)<<7);
          U z=i?q.y:q.x;
          mma(c[i],de4(z<<12,s0),de4(z<<4,s1),x0);
          mma(c[i],de4(z<<8,s0),de4(z,s1),x1);
        }
    }
 }else{
    uint2 bs={};
    #pragma unroll R
    for(int j=part;j<128;j+=4){
        U x0=0,x1=0;
        if(Act!=2||live){
          x0=load_input<Mode>(X+row*1024+j*8+pair);
          x1=load_input<Mode>(X+row*1024+j*8+pair+4);
        }
        uint4 w=load_weight<Mode>(W+j*2048+wl*8+start*2);
        if((j&7)==part)bs=*reinterpret_cast<const uint2*>(scales+(j>>3)*512+g*8+start*2);
        #pragma unroll
        for(int i=0;i<2;i++){
          U sc=mulh(i?bs.y:bs.x,0x5c005c00u);
          U s0=twice(sc),s1=twice(sc>>16);
          U u=i?w.z:w.x,v=i?w.w:w.y;
          mma(c[i],de8(u<<8,s0),de8(v<<8,s1),x0);
          mma(c[i],de8(u,s0),de8(v,s1),x1);
        }
    }
 }
 U bits=((lane&3)<2?task.lo:task.hi)>>(16*(lane&1));
 __shared__ float4 buf[4][2][64];
 #pragma unroll
 for(int q=0;q<2;q++)
   buf[part][q][tid]=make_float4(c[q][0],c[q][2],c[q][1],c[q][3]);
 __syncthreads();
 if(part>=2)return;
 U sel=(bits>>(8*side))&255;
 if(Filter&&!sel)return;
 float4 sum;
 #pragma unroll
 for(int q=0;q<4;q++){
    float2* p=reinterpret_cast<float2*>(buf[q][part]);
    float2 x=p[2*lane+side],y=p[64+2*lane+side];
    float4 v=make_float4(x.x,x.y,y.x,y.y);
    sum=q==0?v:plus4(sum,v);
 }
 int base=64*((blockIdx.x%8)/2)+(part+start)*16+g;
 while(sel){
    int r=((lane&3)*2+side)*8+__ffs(sel)-1;
    finish<0,1>(sum.x,sum.z,alpha,base,r,act,raw,table);
    finish<0,1>(sum.y,sum.w,alpha,base+8,r,act,raw,table);
    sel&=sel-1;
 }
}
'''+c+'''
#define PICK(k,r,o,a,f) case k:narrow13<r,o,a,f><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
'''
for order in [0,1]:
 for rep in [2,4,8]:
    for act,flt in [(1,0),(2,1)]:out+=f' PICK({order*100+10*rep+act},{rep},{order},{act},{flt});\n'
out+=''' default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
}
'''
(src/'w13.cu').write_text(out)
