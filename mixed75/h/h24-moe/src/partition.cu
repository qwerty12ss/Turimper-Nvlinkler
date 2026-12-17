#include <cuda_runtime.h>
constexpr int CAP=832, N=36864;
// A full wave costs 5 units per resident group, the final wave is partially elastic.
__device__ __forceinline__ int wave(int tiles,int cap){
    return tiles ? ((tiles+cap-1)/cap)*3*1024+tiles*2048/cap : 0;
}
__device__ __forceinline__ int score(int total,int m){
    int b=total-m;
    // Costs scaled by 100. W13 rates 1 and .55, W2 .16 and .112.
    return wave(b*2,136)*100+wave(m*4,204)*55+wave(b*8,136)*16+wave(m*16,204)*11;
}
// For each source block compute a stable destination index, encoded by sign.
__global__ void classify(const int* rows,const int* exp,const int* num,int* order,
                         int* e64,int* e32,int* counts,int threshold){
    __shared__ int hist[27];
    int i=threadIdx.x, w=i/32, lane=i%32, total=*num/64;
    bool small=i<total && rows[i*64+(threshold?threshold:32)]>=N;
    unsigned bits=__ballot_sync(0xffffffff,small);
    if(!lane)hist[w]=__popc(bits);
    __syncthreads();
    if(!w){
        int sum=lane<26?hist[lane]:0;
        #pragma unroll
        for(int d=1;d<32;d*=2){
            int f=__shfl_up_sync(~0u,sum,d);
            if(lane>=d)sum+=f;
        }
        if(lane<26)hist[lane]=sum;
        int take=__shfl_sync(~0u,sum,25);
        if(!threshold){
            int trial=lane==0 ? 0 : lane==1 ? take :
                lane<8 ? (lane-1)*51 : lane<16 ? total-(lane-8+total/68-6)*68 :
                lane<24 ? (lane-16)*204/16 : total-((lane-24)+total/17-7)*17;
            trial=max(0,min(trial,take));
            long long metric=(long long)score(total,trial)*1024+trial;
            #pragma unroll
            for(int d=16;d;d/=2){
                long long b=__shfl_xor_sync(~0u,metric,d);
                if(b<metric)metric=b;
            }
            take=metric%1024;
        }
        if(!lane){hist[26]=take;counts[0]=(total-take)*64;counts[1]=take*32;}
    }
    __syncthreads();
    if(i>=total)return;
    int pos=(w?hist[w-1]:0)+__popc(bits&((1u<<lane)-1));
    pos=min(pos,hist[26]);
    if(small && pos<hist[26]){e32[pos]=exp[i];order[i]=~pos;}
    else{e64[i-pos]=exp[i];order[i]=i-pos;}
}
__global__ void move_blocks(const int4* rows,const int* num,const int* order,int4* a,int4* b){
    int i=blockIdx.x*8+threadIdx.x/16,j=threadIdx.x%16;
    if(i*64>=*num)return;
    int k=order[i];
    if(k>=0)a[k*16+j]=rows[i*16+j];
    else if(j<8)b[(~k)*8+j]=rows[i*16+j];
}
extern "C" int partition(const int* rows,const int* exp,const int* num,int* scratch,int t,cudaStream_t stream){
    if(t<0||t>32)return -1;
    int *order=scratch+96*CAP;
    classify<<<1,CAP,0,stream>>>(rows,exp,num,order,order+CAP,order+2*CAP,order+3*CAP,t);
    move_blocks<<<CAP/8,128,0,stream>>>((const int4*)rows,num,order,(int4*)scratch,(int4*)(scratch+64*CAP));
    return cudaPeekAtLastError();
}
