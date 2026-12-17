// Request-private coefficients. Only applicable to one local greedy request.
struct Online17 {
    float w[16],acc[16],X[7][16][16],p[7][16];
    int token[7][16],steps,total;
};
__device__ Online17 a17;
__device__ int recent17[248320];
__device__ __constant__ int variant17;
__device__ __constant__ float ff17[545];
extern "C" int config17(int v,const float* weights,cudaStream_t stream){
    if(v<0 || v>3 || !weights)return cudaErrorInvalidValue;
    auto err=cudaMemcpyToSymbol(variant17,&v,sizeof(v));if(err)return err;
    err=cudaMemcpyToSymbol(ff17,weights,sizeof(ff17));if(err)return err;
    void* a;err=cudaGetSymbolAddress(&a,a17);if(err)return err;
    err=cudaMemsetAsync(a,0,sizeof(a17),stream);if(err)return err;
    if(v>=2){err=cudaGetSymbolAddress(&a,recent17);if(err)return err;
        err=cudaMemsetAsync(a,0,sizeof(recent17),stream);}
    return err;
}
extern "C" int read17(void *host){
    return cudaMemcpyFromSymbol(host,a17,32*sizeof(float));
}
__device__ __forceinline__ float clip17(float x,float low,float high){
    return fminf(high,fmaxf(low,x));
}
__device__ __forceinline__ float prob17(int u,int i,int level,int branch,int parentCol,int ordinal,
        int id,bool injected17,float unaryScore,float unaryFirst,float edgeScore,float highScore,
        float factor,float p,float z,bool suggested,bool reuse,bool replacedParent,float mass,int match17,int bin17,float equalParent17){
    float best=p,second=-1.f;
    float entropy=-p*__logf(fmaxf(p,1.e-14f));
    #pragma unroll
    for(int q=8;q;q>>=1){
        float a=__shfl_xor_sync(0xffff,best,q,16),b=__shfl_xor_sync(0xffff,second,q,16);
        second=fmaxf(fminf(a,best),fmaxf(b,second));best=fmaxf(best,a);
        entropy+=__shfl_xor_sync(0xffff,entropy,q,16);
    }
    const int first=__ffs(__ballot_sync(0xffff,p==best))-1;
    float prior=__logf(fmaxf(1.e-14f,p*factor));
    float F[16]={1.f,clip17(prior/6.f,-2.f,0.f),p,best,float(first==i),
        injected17?0.f:clip17(.3f*(edgeScore-unaryScore),-3.f,3.f),
        injected17?0.f:clip17(.25f*(unaryScore-unaryFirst),-3.f,0.f),
        clip17((highScore-16.f)*.2f,-2.f,2.f),float(suggested),float(injected17),level/6.f,
        float(branch),float(parentCol!=0),float(i==0),factor,float(reuse)};
    float y=prior;
    if(variant17&2){
        int last=recent17[id],age=last?a17.total-last:100000;
        float g[32]={F[1],p,best,second,.5f*entropy,F[4],F[5],F[6],F[7],
            .3f*z,F[8],F[9],F[10],float(level==0),F[11],F[12],ordinal*.25f,
            float(replacedParent),F[15],0.f,float(last!=0),float(age<=24),float(age<=384),
            0.f,F[13],factor,mass,0.f,0,0,0,0};
        g[19]=match17*.125f;g[23]=equalParent17;g[27]=bin17/3.f;
        float a[16];
        #pragma unroll
        for(int j=0;j<16;j++)a[j]=ff17[512+j];
        #pragma unroll
        for(int k=0;k<28;k++){
            #pragma unroll
            for(int j=0;j<16;j++)a[j]=fmaf(g[k],ff17[16*k+j],a[j]);
        }
        y+=ff17[544];
        #pragma unroll
        for(int j=0;j<16;j++)y=fmaf(fmaxf(a[j],0.f),ff17[528+j],y);
    }
    if(variant17&1){
        #pragma unroll
        for(int j=0;j<16;j++){
            y=fmaf(a17.w[j],F[j],y);
            a17.X[u][j][i]=F[j];
        }
    }
    float e=__expf(clip17(y,-40.f,15.f)),den=e;
    #pragma unroll
    for(int q=8;q;q>>=1)den+=__shfl_xor_sync(0xffff,den,q,16);
    float post=e/(den+fmaxf(1.e-7f,1.f-factor));
    if(variant17&1){a17.p[u][i]=post;a17.token[u][i]=id;}
    return post;
}
__device__ __forceinline__ void update17(const int *target,const int *tokens,const int *path,const int *out,int n){
    int i=threadIdx.x;
    if((variant17&1)&&i<16){
        float grad=0;
        #pragma unroll 1
        for(int pos=0;pos<n;pos++){
            const int u=path[pos];if(u==7)continue;
            float diff=(a17.token[u][i]==target[u])-a17.p[u][i];
            #pragma unroll
            for(int k=0;k<16;k++){
                float value=__shfl_sync(0xffff,diff,k,16);
                grad=fmaf(value,a17.X[u][i][k],grad);
            }
        }
        grad-=.002f*a17.w[i];
        float g2=a17.acc[i]+grad*grad;
        a17.acc[i]=g2;
        a17.w[i]=clip17(a17.w[i]+.2f*grad*rsqrtf(g2+1.f),-3.f,3.f);
    }
    if(!i){
        if(variant17&2){
            if(!a17.total)recent17[tokens[0]]=++a17.total;
            for(int j=0;j<n;j++)if(unsigned(out[j])<248320)recent17[out[j]]=++a17.total;
        }
        ++a17.steps;
    }
}
