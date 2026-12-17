// Runtime selector, changed only between requests. The captured function
// always has 128 threads. For the compact path only warp zero proceeds.
__device__ __constant__ int variant12;

extern "C" int config12(int variant){
    if(variant<0 || variant>9)return cudaErrorInvalidValue;
    return cudaMemcpyToSymbol(variant12,&variant,sizeof(variant));
}
__device__ __forceinline__ void choose12(float alt,int other,float& value,int& index) {
    if(alt>value || (alt==value && other<index)) {value=alt;index=other;}
}

// Slots are banked over the lanes. In each bank one lane owns two nodes
// separated by 16 lanes. Invalid selected entries stay -1. 32×4 = 128.
// A warp-wide tie is resolved by the original lowest flattened index.
__device__ __forceinline__ void build12(Node *output,const int *ids,const float *score,
                                         const float *unary,int *draft,int variant){
    int i=threadIdx.x;
    __shared__ Node tree[8];
    __shared__ int depth[8], col[8], num[8], side[8],injected[8];
    __shared__ float mass[8];
    #include "parameters.inc"
    const int limit=variant==2?5:((variant==3||variant==4||variant==7)?7:width);
    const bool mod_edge=variant==3 || variant==6;
    const bool mod_inject=variant==3 || variant==5 || variant==7;
    if(i<8){
        num[i]=0;tree[i].children=0;
    }
    if(!i) {
        side[0]=0;depth[0]=0;col[0]=0;mass[0]=1;
        tree[0].parent=-1;
        tree[0].depth=tree[0].ordinal=tree[0].candidate=0;
        tree[0].path[0]=0;
    }
    __syncwarp();
    float f0=-1,f1=-1,f2=-1,f3=-1;
    #pragma unroll 1
    for(int node=1;node<8;node++){
        int u=node-1;
        float own=-1.f;
        /*SCORE*/
        own=__shfl_sync(0xffffffff,own,i&15);
        if((i>>4)==(u&1)){
            if(u<2)f0=own;
            else if(u<4)f1=own;
            else if(u<6)f2=own;
            else f3=own;
        }
        float value=f0;
        int index=i;
        choose12(f1,i+32,value,index);
        choose12(f2,i+64,value,index);
        choose12(f3,i+96,value,index);
        for(int step=16;step;step/=2){
            float alt=__shfl_xor_sync(0xffffffff,value,step);
            int other=__shfl_xor_sync(0xffffffff,index,step);
            choose12(alt,other,value,index);
        }
        __syncwarp(); // publication of injected and complete prior reads
        int p=index>>4,k=index&15;
        int count=num[p]+1;
        bool exclude=count>=limit;
        if((i>>4)==(p&1) && (exclude || (i&15)==k)){
            if(p<2)f0=-1;
            else if(p<4)f1=-1;
            else if(p<6)f2=-1;
            else f3=-1;
        }
        __syncwarp();
        int d=depth[p]+1;
        if(i<d)tree[node].path[i]=tree[p].path[i];
        if(!i){
            mass[node]=value;
            bool sub=k==15 && injected[p]>=0;
            depth[node]=d;col[node]=sub?0:k;
            side[node]=side[p]||count>1;
            Node& n=tree[node];
            n.depth=d;n.parent=p;n.candidate=k;
            n.ordinal=count-1;
            num[p]=count;
            tree[p].children=count;
            n.token=sub?injected[p]:ids[(d-1)*16+k];
            draft[node-1]=n.token;
            n.path[d]=node;
        }
        __syncwarp();
    }
    // Preserve every byte that the original builder leaves untouched.
    #pragma unroll
    for(int j=0;j<4;j++){
        int row=j*2+(i>>4), k=i&15;
        bool used=k<=depth[row] || (k>=8 && k<=13 && (row || k!=10));
        if(used)((int*)output)[32*j+i]=((int*)tree)[32*j+i];
    }
}
