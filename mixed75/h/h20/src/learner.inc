// Request upload happens before any replay. No host dependency during K7.
struct Profile19 {float w[16],acc[16];};
struct Prefix19 {int action;Profile19 after;};
struct Window19 {int start,n;Profile19 initial[4]; Prefix19 prefix[8];};
static_assert(sizeof(Window19)==394*4);
__device__ __constant__ int mask19;
__device__ __constant__ float theta19[32];
__device__ Window19 ring19[4];
__device__ Profile19 state19[4];
__device__ int phase19[8],start19,root19;
extern "C" int config19(int mask,const float *theta,const float *seed,cudaStream_t stream){
    if(mask<0 || mask>=64 || !theta || !seed)return cudaErrorInvalidValue;
    auto e=cudaMemcpyToSymbol(mask19,&mask,sizeof(mask));if(e)return e;
    e=cudaMemcpyToSymbol(theta19,theta,sizeof(theta19));if(e)return e;
    e=cudaMemcpyToSymbol(state19,seed,sizeof(state19));if(e)return e;
    int zero=0;
    e=cudaMemcpyToSymbol(start19,&zero,sizeof(zero));if(e)return e;
    e=cudaMemcpyToSymbol(root19,&zero,sizeof(zero));if(e)return e;
    if(mask&1){
        void *base=nullptr;e=cudaGetSymbolAddress(&base,ring19);if(e)return e;
        return cudaMemsetAsync(base,0,sizeof(ring19),stream);
    }
    return cudaSuccess;
}
extern "C" int snapshot19(void *p,int ring){
    if(ring)return cudaMemcpyFromSymbol(p,ring19,sizeof(ring19));
    return cudaMemcpyFromSymbol(p,state19,sizeof(state19));
}
__device__ __forceinline__ int advance19(int s,int id){
    if(id==248068)return 0; // think
    if(id==248069||id==248059)return 1; // ordinary text
    if(id==248058)return 2; // tool call including its arguments
    if((id==52451||id==71093)&&s!=2)
        return s==0?4:s==4?0:s==1?3:1;
    return s;
}
__device__ __forceinline__ int action19(int s){return s==4?3:s;}
// One lane per coefficient. Before each window the seed is immutable. A prefix
// ending inside that window requires the gradient only through that position.
__device__ __forceinline__ void update19(const int *target,const int *path,int n){
    int i=threadIdx.x;
    int slot=a17.steps&3;
    Window19 &win=ring19[slot];
    const bool journal=mask19&1;
    if(i<16){
        if(journal){
            if(!i){win.start=start19;win.n=n;}
            #pragma unroll
            for(int j=0;j<4;j++){
                win.initial[j].w[i]=state19[j].w[i];win.initial[j].acc[i]=state19[j].acc[i];
            }
        }
        float g0=0,g1=0,g2=0,g3=0;
        #pragma unroll 1
        for(int pos=0;pos<n;pos++){
            const int u=path[pos],k=action19(phase19[u]);
            if(!i&&journal)win.prefix[pos].action=u==7?-1:k;
            if(u==7)continue; // unexpanded leaf has no training row
            float grad=k==0?g0:k==1?g1:k==2?g2:g3;
            float diff=(a17.token[u][i]==target[u])-a17.p[u][i];
            #pragma unroll
            for(int j=0;j<16;j++)grad=fmaf(__shfl_sync(0xffff,diff,j,16),a17.X[u][i][j],grad);
            if(k==0)g0=grad;if(k==1)g1=grad;if(k==2)g2=grad;if(k==3)g3=grad;
            if(journal){
                float v=state19[k].w[i],r=grad-.002f*v;
                float sum=state19[k].acc[i]+r*r;
                win.prefix[pos].after.w[i]=clip17(v+.2f*r*rsqrtf(sum+1.f),-3.f,3.f);
                win.prefix[pos].after.acc[i]=sum;
            }
        }
        #pragma unroll
        for(int k=0;k<4;k++){
            if(k && !(mask19&4))break;
            float grad=k==0?g0:k==1?g1:k==2?g2:g3;
            bool seen=false;
            for(int j=0;j<n;j++)if(path[j]!=7 && action19(phase19[path[j]])==k)seen=true;
            if(seen){
                float v=state19[k].w[i],r=grad-.002f*v;
                float sum=state19[k].acc[i]+r*r;
                state19[k].acc[i]=sum;
                state19[k].w[i]=clip17(v+.2f*r*rsqrtf(sum+1.f),-3.f,3.f);
            }
        }
    }
    __syncwarp();
    if(!i){
        start19+=n;
        if(mask19&4)root19=phase19[path[n-1]]; // next call consumes its actual anchor
    }
}
// Residual score. x is conditional on the path, c calibrates outside mass.
__device__ __forceinline__ float adjust19(int u,int i,int level,int branch,
        int id,bool external,int ordinal,bool replaced,float factor,float z,
        float p,float best,float second,float entropy,int parentCol,float high,
        float r,float v,float suggest,const Node *tree,int age,float rowDelta){
    int parent=level>=2?tree[u].parent:0;
    bool different=level>=2&&tree[parent].candidate!=0;
    float a=fminf(age,3)/3.f;
    float y=0;
    if(mask19&8){
        float prev=level>=2&&!external&&tree[parent].token==id;
        float gp=level>=3&&!external&&tree[tree[parent].parent].token==id;
        float x[16]={prev,gp,prev*branch,gp*branch,r*different,v*different,suggest*different,p*different,
             rowDelta,rowDelta*a,r*a,v*a,p*a,suggest*a,r*prev,r*gp};
        #pragma unroll
        for(int j=0;j<16;j++)y=fmaf(x[j],theta19[j],y);
    }
    if(mask19&32){
        float c[16]={1.f,best,second,.5f*entropy,clip17((high-16)*.2f,-2,2),z*.3f,
             level/6.f,float(level==0),float(branch),float(parentCol!=0),ordinal*.25f,
             float(replaced),factor,a,float(different),best*branch};
        #pragma unroll
        for(int j=0;j<16;j++)y=fmaf(c[j],theta19[16+j],y);
    }
    return y;
}
