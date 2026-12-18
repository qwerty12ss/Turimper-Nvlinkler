#define main unused_probe_main
#include "../draft/width_probe.cu"
#undef main
namespace probe {
using namespace compact75;
template<int W,int K,int LANES,int R>
void variant(int d,int n,int block,const unsigned *w,const float *x,float *y,std::vector<float> &base) {
    auto s=main_s[d];
    if(n%(block/LANES*R))return;
    measure(d,"dense",W,K*100000+n,(R==2&&block==128)?0:R*1000+block,[&](){
        gemv<W,K,false,LANES,R><<<n/(block/LANES*R),block,0,s>>>(w,x,y,n);
    },y,base,24);
}
template<int W,int K,int LANES=32>
void check(int d,int n,const unsigned *w,const float *x,float *y) {
    std::vector<float> base(W*n);
    variant<W,K,LANES,2>(d,n,128,w,x,y,base);
    for(int block:{64,128,256}){
        if(block!=128)variant<W,K,LANES,2>(d,n,block,w,x,y,base);
        variant<W,K,LANES,1>(d,n,block,w,x,y,base);
        variant<W,K,LANES,3>(d,n,block,w,x,y,base);
        variant<W,K,LANES,4>(d,n,block,w,x,y,base);
    }
    variant<W,K,LANES,2>(d,n,128,w,x,y,base);
}
template<int W>
void shapes(int d,const unsigned *w,const float *x,float *y) {
    check<W,3072>(d,9264,w,x,y);
    check<W,3072>(d,16384,w,x,y);
    check<W,3072>(d,2048,w,x,y);
    check<W,1536>(d,1536,w,x,y);
    check<W,4096>(d,1536,w,x,y);
    check<W,2048,16>(d,3072,w,x,y);
    check<W,6144,16>(d,3072,w,x,y);
}
void sweep(){
    std::mt19937 rng(75);
    std::uniform_real_distribution<float> f(-1,1);
    std::vector<float> x(6144*6);
    for(auto &k:x)k=f(rng);
    std::vector<unsigned> packed(16384*3072/256*104);
    for(auto &k:packed)k=rng()&0x77777777u;
    printf("kernel,device,width,n,mode,median_us,low_us,high_us\n");
    for(int d:{0,1}){
        use(d);
        CK(cudaStreamCreateWithFlags(&main_s[d],cudaStreamNonBlocking));
        auto w=alloc<unsigned>(packed.size());
        auto in=alloc<float>(x.size()),out=alloc<float>(6*16384);
        put(w,packed.data(),packed.size());put(in,x.data(),x.size());
        shapes<2>(d,w,in,out);
        shapes<3>(d,w,in,out);
        shapes<4>(d,w,in,out);
        shapes<5>(d,w,in,out);
        shapes<6>(d,w,in,out);
    }
}
}
int main(){probe::sweep();}
