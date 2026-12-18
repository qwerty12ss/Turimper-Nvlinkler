// Duplicate a fixed part of the frozen index on the peer during verification.
// KV for attention itself stays on its owner; all thresholding runs there.
struct Mirror {half** mirror; int cut;};
static Mirror part[72];
extern "C" int add_mirror(int i,half** table,int n) {
    if(i<0||i>=72||n<0||n>196608||n%256)return 1;
    part[i]={table,n};
    return 0;
}
template<int W> __global__ void fetch_query(Multi* out,const Multi* in){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    out->q[i]=in->q[i];
    if(i<W*4)out->kw[(i/4)*132+128+i%4]=in->kw[(i/4)*132+128+i%4];
}
template<int W> __global__ void share_scores(float* dst,const float* src){
    int t=blockIdx.y*262144+blockIdx.x*256+threadIdx.x;
    dst[t]=src[t];
}
template<int W> static void distributed(Multi* u,half** local,const int* pos,int d,int layer){
    auto s=main_s[d],peer=main_s[1-d];
    auto p=multi[1-d];
    auto mirror=part[layer];
    if(!mirror.cut){
        many_query::score<W><<<256,128,0,s>>>(u->q,u->kw,local,pos,u->scores,262144);
        return;
    }
    CK(cudaEventRecord(handoff[d],s));
    many_query::score<W,16,1><<<256,128,0,s>>>(u->q,u->kw,local,pos,u->scores,262144,mirror.cut);
    use(1-d);
    CK(cudaStreamWaitEvent(peer,handoff[d]));
    fetch_query<W><<<2*W,256,0,peer>>>(p,u);
    many_query::score<W,16,2><<<256,128,0,peer>>>(p->q,p->kw,mirror.mirror,nullptr,p->scores,262144,mirror.cut);
    share_scores<W><<<dim3(mirror.cut/256,W),256,0,peer>>>(u->scores,p->scores);
    CK(cudaEventRecord(handoff[1-d],peer));
    use(d);
    CK(cudaStreamWaitEvent(s,handoff[1-d]));
}
