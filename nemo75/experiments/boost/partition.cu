// Two-GPU exact local top-k and merge vs the shipping dense transfer.
#define main unused_probe_main
#include "../draft/width_probe.cu"
#undef main
namespace probe {
constexpr int top=2048;
__global__ void setup(int *size, int n) {*size=n;}
__global__ void pack(float *scores, int *map,const int *ids,const float *src,int cut) {
  int j=blockIdx.y*top+threadIdx.x+256*blockIdx.x;
  int i=ids[j];
  map[j]=i;
  scores[blockIdx.y*stride+cut-top+j%top]=src[blockIdx.y*stride+i];
}
__global__ void remap(int *ids, int *map,int cut){
  int j=blockIdx.x*256+threadIdx.x;
  int i=ids[j];
  ids[j]=i<top?map[j/top*top+i]:i+cut-top;
}
template<int W> void test(int d,int n,int cut,int *map,int *local_n,int *remote_n) {
    auto u=multi[d],p=multi[1-d];
    auto s=main_s[d],peer=main_s[1-d];
    std::vector<float> base(W*top);
    put(position[d],&n,1);
    part[0]={tables[1-d],cut};
    for(int cut:{196608,212992,229376,245760,262144})for(int blocks:{256,136,204,272,408,544,816,1088,256}){
      bool merged=W>=3;
      measure(d,"partition",W,cut,(blocks==256 && cut==196608)?0:blocks,[&](){
        CK(cudaEventRecord(handoff[d],s));
        many_query::score<W,16,1><<<blocks,128,0,s>>>(u->q,u->kw,tables[d],position[d],u->scores,stride,cut);
        if(merged)limits<W><<<1,64,0,s>>>(u,cut,position[d]);
        use(1-d);
        CK(cudaStreamWaitEvent(peer,handoff[d]));
        fetch_query<W><<<2*W,256,0,peer>>>(p,u);
        many_query::score<W,16,2><<<blocks,128,0,peer>>>(p->q,p->kw,tables[1-d],nullptr,p->scores,stride,cut);
        if (merged){
            limits<W><<<1,64,0,peer>>>(p,cut,nullptr);
            parallel_select::run(W,stride,p->scores,&p->limit,p->ids,p->scratch,peer);
            gather_top<<<8*W,256,0,peer>>>(u,p,cut);
        } else share_scores<W><<<dim3(cut/256,W),256,0,peer>>>(u->scores,p->scores);
        CK(cudaEventRecord(handoff[1-d],peer));
        use(d);
        CK(cudaStreamWaitEvent(s,handoff[1-d]));
        if(merged){
            parallel_select::run(W,stride,u->scores+cut-top,&u->limit,u->ids,u->scratch,s);
            recover<<<8*W,256,0,s>>>(u,cut);
        }else parallel_select::run(W,stride,u->scores,position[d],u->ids,u->scratch,s);
      },(float*)u->ids,base,6);
    }
}
void compare(){
    std::mt19937 rng(75);
    std::uniform_real_distribution<float> f(-1,1);
    std::vector<half> keys(stride*128);
    for(auto &k:keys) k=__float2half(f(rng));
    std::vector<float> q(512*6),kw(132*6);
    for(auto v:{&q,&kw})for(auto &k:*v) k=f(rng);
    int *nptr[2],*map[2];
    for(int d:{0,1}){
        use(d);
        CK(cudaDeviceEnablePeerAccess(1-d,0));
        CK(cudaStreamCreateWithFlags(&main_s[d],cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&handoff[d],cudaEventDisableTiming));
        multi[d]=alloc<Multi>(1);
        auto k=alloc<half>(keys.size());
        put(k,keys.data(),keys.size());
        half *ptrs[2]={nullptr,k};
        tables[d]=alloc<half *>(2);
        put(tables[d],ptrs,2);
        position[d]=alloc<int>(1);
        nptr[d]=alloc<int>(1);
        map[d]=alloc<int>(6*top);
        put(multi[d]->q,q.data(),q.size());
        put(multi[d]->kw,kw.data(),kw.size());
    }
    printf("kernel,device,width,cut,blocks,median_us,low_us,high_us\n");
    for(int d:{0,1})for(int cut:{196608}){
        use(1-d);
        std::vector<float> pad(6,-INFINITY);
        for(int t=0;t<6;t++)put(multi[1-d]->scores+t*stride+cut,pad.data(),6);
        use(d);
        int n=520192;
        test<2>(d,n,cut,map[d],nptr[d],nptr[1-d]);
        test<3>(d,n,cut,map[d],nptr[d],nptr[1-d]);
        test<4>(d,n,cut,map[d],nptr[d],nptr[1-d]);
        test<5>(d,n,cut,map[d],nptr[d],nptr[1-d]);
        test<6>(d,n,cut,map[d],nptr[d],nptr[1-d]);
    }
}
}
int main(){probe::compare();}
