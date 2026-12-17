#include <cuda/atomic>
#include "alt18.cuh"
D void post(float v,int row,int col,F*l,F*j){
    F low=__float2half_rn(v);
    if(col<256){
        float e=__half2float(low)*.25f;
        l[((col/32)*32+row*4+(col/2)%4)*8+2*((col/8)%4)+col%2]=__float2half_rn(__fmul_rn(e,sigmoid_g(e)));
    }else if(col<260)j[row*4+col-256]=low;
}
struct alignas(8) Four{F v[4];};
template<int MODE,int ORDER>
__global__ void join18(const F*x,const F*w,Four* tmp,U*flags,F*l,F*j,int n){
    int lane=threadIdx.x, tile=ORDER==0?blockIdx.x/8:blockIdx.x%(n/16);
    int s=ORDER==0?(blockIdx.x&7):blockIdx.x/(n/16);
    Frag<true> f;
    project<8192,1024,MODE>(f,x,w,tile,s*1024,nullptr);
    Four* base=tmp+tile*256+lane;
    Four z;
    #pragma unroll
    for(int k=0;k<4;k++)z.v[k]=f.at(k);
    base[s*32]=z;
    __syncwarp();
    U old=0;
    if(!lane)old=cuda::atomic_ref<U,cuda::thread_scope_device>(flags[tile]).fetch_add(1,cuda::memory_order_acq_rel);
    old=__shfl_sync(0xffffffff,old,0);
    if((old&7)!=7)return;
    __syncwarp();
    float sums[4]={};
    #pragma unroll
    for(int i=0;i<8;i++){
        Four a=base[32*i];
        #pragma unroll
        for(int k=0;k<4;k++)sums[k]=__fadd_rn(sums[k],__half2float(a.v[k]));
    }
    #pragma unroll
    for(int k=0;k<4;k++)post(sums[k],(lane%4)*2+k%2,tile*16+lane/4+8*(k/2),l,j);
}
template<int B,int R>
__global__ void local18(const F*x,const F*w,F*l,F*j){
    int t=threadIdx.x,lane=t&31,s=t/32;
    int m=blockIdx.x;
    __shared__ F smem[8*8*B];
    Frag<true> f;
    if constexpr(B==16){
        project<8192,1024,R==1?3:7>(f,x,w,m,s*1024,nullptr);
        #pragma unroll
        for(int i=0;i<4;i++)smem[s*128+lane+i*32]=f.at(i);
    }else{
        int u=lane%4,g=lane/4;
        int idx=(m*B%8)*4+lane%(B*4);
        const U* X=(const U*)x;
        const U* W=(const U*)w;
        #pragma unroll R
        for(int k=0;k<8;k++){
            int wi=at(m*B/16,k+s*8,8192,idx)+((m*B/8)&1)*416;
            U p[13],a[16],in[16];
            #pragma unroll
            for(int q=0;q<3;q++){
                uint4 v=readv(W+loc(wi,idx,q*4));
                p[q*4]=v.x;p[q*4+1]=v.y;p[q*4+2]=v.z;p[q*4+3]=v.w;
            }
            p[12]=read_cg(W+wi+384);
            #pragma unroll
            for(int q=0;q<16;q++)in[q]=X[g*4096+s*512+k*64+4*q+u];
            restore(p,a);
            #pragma unroll
            for(int q=0;q<16;q++)f.step(in[q],0,a[q]);
        }
        if(u<B/2){
            *reinterpret_cast<half2*>(smem+(s*8+g)*B+2*u)=__floats2half2_rn(f.c[0]*.125f,f.c[1]*.125f);
        }
    }
    __syncthreads();
    if(t<B*8){
        float sum=0;
        #pragma unroll
        for(int k=0;k<8;k++)sum=__fadd_rn(sum,__half2float(smem[k*8*B+t]));
        if constexpr(B==16)post(sum,(lane%4)*2+s%2,m*16+lane/4+8*(s/2),l,j);
        else post(sum,t/B,m*B+t%B,l,j);
    }
}
extern "C" int fuse18(int v,const F*x,const F*w,Four*p,U*flags,F*l,F*j,int n,cudaStream_t st){
 if((n!=256&&n!=272)||(!j&&n==272))return -1;
 switch(v){
#define J(id,M,O) case id:join18<M,O><<<n/2,32,0,st>>>(x,w,p,flags,l,j,n);break;
#define B(id,W,R) case id:local18<W,R><<<n/W,256,0,st>>>(x,w,l,j);break;
 J(0,3,0) J(1,3,1) J(2,7,0) J(3,7,1)
 B(4,16,1) B(5,16,2) B(6,8,1) B(7,8,2) B(8,4,1) B(9,4,2) B(10,8,4) B(11,4,4)
 default:return -1;}
 return cudaPeekAtLastError();
}
