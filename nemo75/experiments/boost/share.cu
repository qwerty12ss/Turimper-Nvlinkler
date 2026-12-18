#define main unused_probe_main
#include "../draft/width_probe.cu"
#undef main
namespace verify75 {
#include "dual_expert.cuh"
#include "single.inc"
}
namespace probe {
using namespace verify75;
__global__ void init(unsigned *x,int n,unsigned mask,unsigned bias){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n)x[i]=(((i*2654435761u)^(i*23771213u>>11))&mask)+bias;
}
void share(){
    printf("kernel,device,width,n,mode,median_us,low_us,high_us\n");
    for(int d:{0,1}){
        use(d);
        CK(cudaStreamCreateWithFlags(&main_s[d],cudaStreamNonBlocking));
        auto s=main_s[d];
        auto w=alloc<U>(60*2*BYTES),sc=alloc<U>(60*2*BYTES/16);
        int n=60*2*BYTES/4;
        init<<<n/256,256>>>((unsigned*)w,n,~0u,0);
        init<<<n/4096,256>>>((unsigned*)sc,n/16,0x03030303,0x77777777);
        CK(cudaDeviceSynchronize());
        Bank bank={nullptr,w,sc,nullptr};
        auto routes=alloc<Route>(6);
        auto plan=alloc<Plan>(1);
        auto pairs=alloc<int2>(30);
        auto tmp=alloc<float>(H*60), out=alloc<float>(L*60);
        std::mt19937 rng(75);
        std::uniform_real_distribution<float> f(-1,1);
        for(int width:{2,3,4,5,6})for(int ratio:{0,1,2}) {
            int cells=T*width;
            int dup=ratio==0?0:ratio==1?(width==2?3:cells/4):cells/2;
            Route r[6]={};
            Plan p={};
            int2 pair[30];
            for(int j=0;j<cells;j++) {
                int id=j<cells-dup?j:j-(cells-dup);
                r[j/T].ids[j%T]=p.slot[j]=id;
                r[j/T].weights[j%T]=f(rng);
                if(j>=cells-dup)pair[id]=make_int2(id,j);
            }
            // In the 30-route case, keep duplicates on different rows.
            for(auto &row:r)for(auto &x:row.x)x=f(rng);
            put(plan,&p,1);put(pairs,pair,dup);put(routes,r,6);
            std::vector<float> base(cells*L);
            for(int mode:{0,1,2,4,5}){
                if(!dup&&mode) continue;
                measure(d,"pair",width,dup,mode,[&](){
                    int first=mode?dup:0,regular=mode?cells-2*dup:cells;
                    if(regular){
                        // Use the ordinary kernel on unpaired cells, translating
                        // the aligned route number via a remapped scalar plan.
                        single<false,4><<<dim3(H/16,regular),128,0,s>>>(bank,routes,nullptr,tmp,plan,nullptr,first);
                    }
                    if(mode==1)duo<false,1><<<dim3(H/4,dup),128,0,s>>>(bank,routes,nullptr,tmp,plan,nullptr,pairs);
                    if(mode==2||mode==5)duo<false,2><<<dim3(H/8,dup),128,0,s>>>(bank,routes,nullptr,tmp,plan,nullptr,pairs);
                    if(mode==4)duo<false,4><<<dim3(H/16,dup),128,0,s>>>(bank,routes,nullptr,tmp,plan,nullptr,pairs);
                    if(regular)single<true,2><<<dim3(L/8,regular),128,0,s>>>(bank,routes,tmp,out,plan,nullptr,first);
                    if(mode==1||mode==5)duo<true,1><<<dim3(L/4,dup),128,0,s>>>(bank,routes,tmp,out,plan,nullptr,pairs);
                    if(mode==2||mode==4)duo<true,2><<<dim3(L/8,dup),128,0,s>>>(bank,routes,tmp,out,plan,nullptr,pairs);
                },out,base,16);
            }
        }
    }
}
}
int main(){probe::share();}
