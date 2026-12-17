from pathlib import Path
import hashlib
def variants():
    for method in (0,1,2):
        for layout in range(5):
            for filter in (0,1):
                key=100+method*100+layout*10+filter
                yield key,method,layout,filter
                if filter and layout in (0,1,2,3) and not (method==1 and layout in (0,2)):yield 1000+key,method,layout,filter
m=Path('rate.cu').read_text()
a=m[:m.index('template<int S,int Mode,int Act,int Split>')]
a+=r'''
template<int Method>
__device__ __forceinline__ half exact_activation(half gate,half up,const half*table) {
 half v;
 if constexpr(Method==0){
   const float x=__half2float(gate);
   v=__float2half_rn(x/(1.f+expf(-x)));
 }else if constexpr(Method==1){
   v=table[__half_as_ushort(gate)];
 }else{
   unsigned short a;
   asm("ld.global.L1::evict_last.u16 %0,[%1];":"=h"(a):"l"(table+__half_as_ushort(gate)));
   v=__ushort_as_half(a);
 }
 const float u=__fadd_rn(__half2float(up),0.f);
 return __float2half_rn(__half2float(v)*u);
}
template<int M>
__global__ void audit_silu(const half*x,half*y,const half*table,int n){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 const int j=(i/256)*512+(i&255);
 y[i]=exact_activation<M>(x[j],x[j+256],table);
}
extern "C" int audit_activation(const half*x,half*y,const half*t,int n,int v,cudaStream_t stream){
 if(n<=0||n%256||v<0||v>2)return cudaErrorInvalidValue;
#define CASE(i) case i:audit_silu<i><<<n/256,256,0,stream>>>(x,y,t,n);break
 switch(v){CASE(0);CASE(1);CASE(2);}
#undef CASE
 return cudaPeekAtLastError();
}
__device__ __forceinline__ float4 plus4(float4 a,float4 b){
 return make_float4(__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y),__fadd_rn(a.z,b.z),__fadd_rn(a.w,b.w));
}
template<int M>
__device__ __forceinline__ void finish(float g,float u,float alpha,int col,int row,half* act,half* raw,const half* table){
 const half gate=__float2half_rn(g*alpha);
 const half up=__float2half_rn(u*alpha);
 if(raw){
    raw[row*512+col]=gate;
    raw[row*512+col+256]=up;
 }
 act[row*256+col]=exact_activation<M>(gate,up,table);
}
template<int M,int Lay,int Filter>
__global__ void merge13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* act,half* raw,const half* table){
 constexpr int S=4,Mode=2,Act=1;
'''
first=m.index('const int t=threadIdx.x,lane=t&31,part=t>>6,tid=t&63;')
last=m.index(' bool visible=bits',first)
a+=m[first:last].replace('2*(blockIdx.x%4)+((t>>5)&1)','(blockIdx.x%4)+4*((t>>5)&1)')
a+=r'''
 __shared__ float4 buf[4][4][64];
 constexpr bool by_token=(Lay%2==0);
 const int side=tid>>5;
 const int base=64*(blockIdx.x%4)+part*16+lane/4;
 #pragma unroll
 for(int q=0;q<4;q++){
   const float4 v=by_token ? make_float4(c[q][0],c[q][2],c[q][1],c[q][3])
                           : make_float4(c[q][0],c[q][1],c[q][2],c[q][3]);
   if constexpr(Lay==2||Lay==3){
      float2* dest=reinterpret_cast<float2*>(buf[part][q]);
      dest[2*lane+side]=make_float2(v.x,v.y);
      dest[64+2*lane+side]=make_float2(v.z,v.w);
   }else buf[part][q][tid]=v;
 }
 __syncthreads();
 if constexpr(Lay==4){
   if(side)return;
   if(Filter&&!(bits&65535))return;
   float4 g=buf[0][part][lane],u=buf[0][part][lane+32];
   #pragma unroll
   for(int q=1;q<4;q++){
      g=plus4(g,buf[q][part][lane]);
      u=plus4(u,buf[q][part][lane+32]);
   }
   #pragma unroll
   for(int z=0;z<2;z++){
     U sel=(bits>>(z*8))&255;
     while(sel){
        int r=((lane&3)*2+z)*8+__ffs(sel)-1;
        finish<M>(z?g.z:g.x,z?u.z:u.x,alpha,base,r,act,raw,table);
        finish<M>(z?g.w:g.y,z?u.w:u.y,alpha,base+8,r,act,raw,table);
        sel&=sel-1;
     }
   }
 }else{
   if(Filter&&(by_token? !((bits>>(8*side))&255) : !(bits&65535)))return;
   float4 sum;
   #pragma unroll
   for(int q=0;q<4;q++){
      float4 src;
      if constexpr(Lay<2){
         float2* p=reinterpret_cast<float2*>(buf[q][part]);
         float2 g=p[2*lane+side],u=p[64+2*lane+side];
         src=make_float4(g.x,g.y,u.x,u.y);
      }else src=buf[q][part][tid];
      sum=q==0?src:plus4(sum,src);
   }
   if constexpr(by_token){
     U sel=(bits>>(8*side))&255;
     while(sel){
        int r=((lane&3)*2+side)*8+__ffs(sel)-1;
        finish<M>(sum.x,sum.z,alpha,base,r,act,raw,table);
        finish<M>(sum.y,sum.w,alpha,base+8,r,act,raw,table);
        sel&=sel-1;
     }
   }else{
     #pragma unroll
     for(int z=0;z<2;z++){
       U sel=(bits>>(8*z))&255;
       while(sel){
         int r=((lane&3)*2+z)*8+__ffs(sel)-1;
         finish<M>(z?sum.y:sum.x,z?sum.w:sum.z,alpha,base+8*side,r,act,raw,table);
         sel&=sel-1;
       }
     }
   }
 }
}
extern "C" int merge13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
 if((key%1000)>=200 && !table)return cudaErrorInvalidValue;
#define MERGE(k,m,l,f) case k:merge13<m,l,f><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
'''
left=a.index('template<int M,int Lay,int Filter>')
right=a.index('extern "C" int merge13_call')
func=a[left:right].replace('__global__ void merge13', '__global__ void __launch_bounds__(256,4) bounded_merge13')
a=a[:right]+func+a[right:]
macro=next(line for line in a.splitlines() if line.startswith('#define MERGE('))
a=a.replace(macro,macro+'\n'+macro.replace('MERGE(','BOUNDED(').replace('merge13<','bounded_merge13<'))
for args in variants():a+=('    MERGE(' if args[0]<1000 else '    BOUNDED(')+','.join(map(str,args))+');\n' 
a+=r'''    default:return cudaErrorInvalidValue;
 }
#undef MERGE
 return cudaPeekAtLastError();
}'''
if __name__=='__main__':
    Path('merge.cu').write_text(a)
    print(hashlib.sha256(a.encode()).hexdigest())
