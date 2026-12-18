#define main unused_probe_main
#include "../draft/width_probe.cu"
#undef main
namespace verify75 {
template <bool down, int R, int S>
__global__ void striped_panel(Bank bank, const Route *routes, const float *tmp, float *out,
                             const Plan *plan, const U *scratch) {
    constexpr int K = down ? H : L, N = down ? L : H;
    int j = S<0 ? blockIdx.y : (blockIdx.x >> (S<0?0:S));
    int bx = S<0 ? blockIdx.x : blockIdx.y*(1<<(S<0?0:S)) + (blockIdx.x & ((1<<(S<0?0:S))-1));
    const Route *rt = routes + j / T;
    int id = rt->ids[j % T], slot = plan->slot[j];
    int row = (bx * 4 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    const U *w =
        slot >= 0 ? resident_page(bank.gpu, slot, 2 * BYTES) : scratch + (-slot - 1) * 2 * BYTES;
    w += (down ? BYTES : 0) + row * (K / 2);
    int scale_start = id * (2 * BYTES / 16) + (down ? BYTES / 16 : 0) + row * (K / 32);
    const float *x = down ? tmp + j * H : rt->x;
    float acc[R] = {};
#pragma unroll
    for (int g = lane; g < K / 32; g += 32) {
        uint4 blocks[R];
        float scale[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            blocks[r] = reinterpret_cast<const uint4 *>(w)[r * (K / 32) + g];
            scale[r] =
                __uint_as_float(exponent_at(bank.scale, scale_start + r * (K / 32) + g) << 23);
        }
        float partial[R] = {};
#pragma unroll
        for (int y = 0; y < 4; y++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                unsigned u = reinterpret_cast<unsigned *>(&blocks[r])[y];
                float vals[8];
                if constexpr (true) {
                    expand_bytes(u, vals);
                    expand_bytes(u >> 16, vals + 4);
                } else {
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        unpack4(u >> (k * 4), vals + k);
                }
#pragma unroll
                for (int k = 0; k < 8; k++)
                    partial[r] = fmaf(vals[k], x[(y * 8 + k) * (K / 32) + g], partial[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++)
            acc[r] += partial[r] * scale[r];
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        int idrow = row + r;
        float result = sum(acc[r]);
        if (lane == 0)
            out[j * N + (down ? idrow : (idrow % 32) * (N / 32) + idrow / 32)] =
                down ? result * rt->weights[j % T] : act(result);
    }
}

template<int S> void both_tiles(int n,Bank b,Route *routes,float *tmp,float *out,Plan *p,cudaStream_t s){
    constexpr int group=1<<(S<0?0:S);
    auto grid=[=](int count){return S<0?dim3(count,n):dim3(n*group,count/group);};
    striped_panel<false,4,S><<<grid(H/16),128,0,s>>>(b,routes,nullptr,tmp,p,nullptr);
    striped_panel<true,2,S><<<grid(L/8),128,0,s>>>(b,routes,tmp,out,p,nullptr);
}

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
            for(int mode:{0,1,2,3,4,5,6,0}){
                measure(d,"striped",width,dup,mode,[&](){
                    switch(mode){
case 0:both_tiles<-1>(cells,bank,routes,tmp,out,plan,s);break;
case 1:both_tiles<0>(cells,bank,routes,tmp,out,plan,s);break;
case 2:both_tiles<1>(cells,bank,routes,tmp,out,plan,s);break;
case 3:both_tiles<2>(cells,bank,routes,tmp,out,plan,s);break;
case 4:both_tiles<3>(cells,bank,routes,tmp,out,plan,s);break;
case 5:both_tiles<4>(cells,bank,routes,tmp,out,plan,s);break;
case 6:both_tiles<5>(cells,bank,routes,tmp,out,plan,s);break;
                    }
                },out,base,16);
            }
        }
    }
}
}
int main(){probe::share();}
