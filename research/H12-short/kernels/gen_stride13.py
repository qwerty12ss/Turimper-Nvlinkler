from pathlib import Path
import hashlib
def variants():
    specs=[
        (2,0,4,2),(2,1,4,2),(2,0,4,5),(2,0,8,2),(4,0,4,2)]
    for f,k,u,m in specs:
        for lay in (0,1,2,3):
            for sparse in (0,1):
                key=200000+f*10000+k*1000+u*100+m*10+lay+(4 if sparse else 0)
                yield key,f,k,u,m,lay,sparse
def make():
    m=Path('merge.cu').read_text()
    n=Path('narrow.cu').read_text()
    a=n[:n.index('template<bool Gate,int F,int Kind,int WARP,int Unroll,int Mode>')]
    a+=m[m.index('template<int Method>\n__device__ __forceinline__ half exact_activation'):m.index('template<int M>\n__global__ void audit_silu')]
    a+=m[m.index('template<int M>\n__device__ __forceinline__ void finish'):m.index('template<int M,int Lay,int Filter>')]
    a+=r'''
template<int F,int Kind,int Unroll,int Mode,int Layout,int Sparse>
__global__ void __launch_bounds__(256,4) stride13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* act,half* raw,const half* table){
 constexpr int L=4/F;
 const int t=threadIdx.x,lane=t&31,part=t>>6,tid=t&63,side=tid>>5;
 const int idx=blockIdx.x/(4*F), stripe=(blockIdx.x/F)%4, sub=blockIdx.x%F;
 if(idx>=*count)return;
 const Task task=tasks[idx];
 int row=lane>>2;
 bool live=((row<4?task.lo:task.hi)>>(8*(row&3)))&255;
 row=live?row:task.first>>3;
 int n64=stripe+4*side;
 Tile<F,Kind> tile(sub,lane);
 float c[L][4]={};
 int f=task.local4;
 float alpha=1;
 if(f>=0){
   alpha=glob[f];
   project<true,true,F,Kind,Unroll,Mode>(W4+f*131072+n64*128,s4+f*32768+n64*32,X+row*1024,part,tile,c);
 }else{
   int e=mapped[task.first]+off;
   project<false,true,F,Kind,Unroll,Mode>(W8+e*262144+n64*256,s8+e*8192+n64*64,X+row*1024,part,tile,c);
 }
 const U bits=((lane&3)<2?task.lo:task.hi)>>(16*(lane&1));
 __shared__ float4 buf[4][L][64];
 if(!Sparse||(bits&65535)){
   #pragma unroll
   for(int q=0;q<L;q++){
     if constexpr(Layout==0){
       buf[part][q][tid]=make_float4(c[q][0],c[q][1],c[q][2],c[q][3]);
     }else if constexpr(Layout==3){
       buf[part][q][tid]=make_float4(c[q][0],c[q][2],c[q][1],c[q][3]);
     }else{
       float* p=reinterpret_cast<float*>(buf[part][q]);
       #pragma unroll
       for(int j=0;j<4;j++){
         if constexpr(Layout==1)p[j*64+tid]=c[q][j];
         else p[j*64+lane*2+side]=c[q][j];
       }
     }
   }
 }
 __syncthreads();
 U sel=(bits>>(side*8))&255;
 if(!sel)return;
 if constexpr(Layout==3){
   if(part>=L)return;
   float2 x,y;
   #pragma unroll
   for(int k=0;k<4;k++){
     const float2 *p=reinterpret_cast<const float2*>(buf[k][part]);
     float2 a=p[2*lane+side],b=p[64+2*lane+side];
     if(k==0){x=a;y=b;}
     else{
       x.x=__fadd_rn(x.x,a.x);x.y=__fadd_rn(x.y,a.y);
       y.x=__fadd_rn(y.x,b.x);y.y=__fadd_rn(y.y,b.y);
     }
   }
   const int col=stripe*64+tile.out+part*16;
   while(sel){
      const int dst=((lane&3)*2+side)*8+__ffs(sel)-1;
      finish<0>(x.x,y.x,alpha,col,dst,act,raw,table);
      finish<0>(x.y,y.y,alpha,col+8,dst,act,raw,table);
      sel&=sel-1;
   }
 }else{
   const int q=part>>1;
   if(q>=L)return;
   const int h=part&1,j=h*2+side;
   float2 acc;
   #pragma unroll
   for(int k=0;k<4;k++){
     const float *p=reinterpret_cast<const float*>(buf[k][q]);
     float2 pair;
     if constexpr(Layout==0)pair=make_float2(p[4*lane+j],p[128+4*lane+j]);
     if constexpr(Layout==1)pair=make_float2(p[64*j+lane],p[64*j+lane+32]);
     if constexpr(Layout==2)pair=reinterpret_cast<const float2*>(p)[j*32+lane];
     if(!k)acc=pair;
     else{acc.x=__fadd_rn(acc.x,pair.x);acc.y=__fadd_rn(acc.y,pair.y);}
   }
   const int col=stripe*64+tile.out+q*16+h*8;
   while(sel){
      const int dst=((lane&3)*2+side)*8+__ffs(sel)-1;
      finish<0>(acc.x,acc.y,alpha,col,dst,act,raw,table);
      sel&=sel-1;
   }
 }
}
extern "C" int stride13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,f,t,u,m,l,s) case k:stride13<f,t,u,m,l,s><<<256*f,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
'''
    for args in variants():a+='    PICK('+','.join(map(str,args))+');\n'
    a+=r'''    default:return cudaErrorInvalidValue;
 }
#undef PICK
 return cudaPeekAtLastError();
}
'''
    return a
if __name__=='__main__':
    a=make();Path('stride13.cu').write_text(a)
    print(hashlib.sha256(a.encode()).hexdigest())
