// One group of lanes owns R adjacent rows. Preserve the FP32 FMA chain
// and shuffle tree of rows(), while loading the same x vector only once.
template<int W,int K,bool activate,int LANES,int R,int U>
__global__ void panel(const half *__restrict__ a,const float *__restrict__ x,float* y,int ys){
    int lane=threadIdx.x%LANES;
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/LANES*R;
    float s[R][W]={};
    #pragma unroll U
    for(int j=lane*8;j<K;j+=8*LANES){
        uint4 w[R];
        float4 vec[W][2];
        #pragma unroll
        for(int r=0;r<R;r++)w[r]=*reinterpret_cast<const uint4*>(a+(row+r)*K+j);
        #pragma unroll
        for(int t=0;t<W;t++){
            vec[t][0]=*reinterpret_cast<const float4*>(x+t*K+j);
            vec[t][1]=*reinterpret_cast<const float4*>(x+t*K+j+4);
        }
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int r=0;r<R;r++){
                float2 f=__half22float2(reinterpret_cast<const half2*>(&w[r])[i]);
                #pragma unroll
                for(int t=0;t<W;t++){
                    const float *z=reinterpret_cast<const float*>(&vec[t]);
                    s[r][t]=fmaf(f.x,z[2*i],s[r][t]);
                    s[r][t]=fmaf(f.y,z[2*i+1],s[r][t]);
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<W;t++){
            float v=s[r][t];
            #pragma unroll
            for(int i=LANES/2;i;i/=2)v+=__shfl_xor_sync(~0u,v,i,LANES);
            if(!lane)y[t*ys+row+r]=activate?act(v):v;
        }
    }
}
