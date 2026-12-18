// Lookup table for the draft, never read by the target.
struct Hints {unsigned char prior[V],history[V];};
static Hints* hints;
static int pick_mode;
static float static_boost,recent_boost;
extern "C" const char* hints_init(int which,float prior,float recent,const unsigned char* cpu){
    try{
        CK(cudaSetDevice(0));
        if(!hints)CK(cudaMalloc(&hints,sizeof(Hints)));
        CK(cudaMemcpy(hints->prior,cpu,V,cudaMemcpyHostToDevice));
        pick_mode=which;static_boost=prior;recent_boost=recent;
    }GUARD;
}
extern "C" const char* begin_history(){
    try{
        CK(cudaSetDevice(0));
        CK(cudaMemsetAsync(hints->history,0,V,main));
    }GUARD;
}
__global__ void record_history(Hints* hints,const Command* c,const int* tok){
    if(threadIdx.x>c->row)return;
    const int id=threadIdx.x?tok[threadIdx.x]:c->token;
    hints->history[id]=1;
}
template<int width,bool bias>
__global__ void shortlist(const float* logits,const Command* cmd,int* ids,int offset,
        int fixed,Hints* lookup,float a,float b){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int index=offset+i;
    float high=-INFINITY;
    const float* row=logits+cmd->row*V;
    #pragma unroll
    for(int k=0;k<V/2/width;k++){
        int id=offset+i+k*width;
        float value=row[id];
        if constexpr(bias)value+=lookup->prior[id]*a+lookup->history[id]*b;
        if(id>=fixed && value>high){high=value;index=id;}
    }
    ids[i]=index-offset;
}
template<int width,bool bias>
static void shortlist_pair(Workspace* u){
    if constexpr(bias)record_history<<<1,32,0,main>>>(hints,&u->cmd,a.tokens);
    shortlist<width,bias><<<width/128,128,0,main>>>(a.logits,&u->cmd,u->ids+common,0,common,hints,static_boost,recent_boost);
    shortlist<width,bias><<<width/128,128,0,main>>>(a.logits,&u->cmd,p[1]->ids,V/2,0,hints,static_boost,recent_boost);
}
