#pragma once
// Each SM reads a 32-element MXFP4 block once for two inputs. The paired
// accumulators have exactly the same order of operations as the scalar panel.
template <bool down,int R>
__global__ void duo(Bank bank, const Route *routes, const float *tmp, float *out,
                    const Plan *plan, const U *scratch, const int2 *pairs) {
    constexpr int K=down?H:L,N=down?L:H;
    int2 pair=pairs[blockIdx.y];
    int j=pair.x,b=pair.y;
    if(j<0)return;
    const Route *rt=routes+j/T,*bt=routes+b/T;
    int id=rt->ids[j%T],slot=plan->slot[j];
    int row=(blockIdx.x*4+threadIdx.x/32)*R,lane=threadIdx.x%32;
    const U *w=slot>=0?resident_page(bank.gpu,slot,2*BYTES):scratch+(-slot-1)*2*BYTES;
    w+=(down?BYTES:0)+row*(K/2);
    int scale_start=id*(2*BYTES/16)+(down?BYTES/16:0)+row*(K/32);
    const float *x=down?tmp+j*H:rt->x,*z=down?tmp+b*H:bt->x;
    float acc[R]={},acc2[R]={};
#pragma unroll
    for(int g=lane;g<K/32;g+=32) {
        uint4 blocks[R];float scale[R];
#pragma unroll
        for(int r=0;r<R;r++){
            blocks[r]=reinterpret_cast<const uint4 *>(w)[r*(K/32)+g];
            scale[r]=__uint_as_float(exponent_at(bank.scale,scale_start+r*(K/32)+g)<<23);
        }
        float partial[R]={},p2[R]={};
#pragma unroll
        for(int y=0;y<4;y++) {
#pragma unroll
            for(int r=0;r<R;r++){
                unsigned u=reinterpret_cast<unsigned *>(&blocks[r])[y];
                float vals[8];
                expand_bytes(u,vals);
                expand_bytes(u>>16,vals+4);
#pragma unroll
                for(int k=0;k<8;k++) {
                    int i=(y*8+k)*(K/32)+g;
                    partial[r]=fmaf(vals[k],x[i],partial[r]);
                    p2[r]=fmaf(vals[k],z[i],p2[r]);
                }
            }
        }
#pragma unroll
        for(int r=0;r<R;r++){
            acc[r]+=partial[r]*scale[r];
            acc2[r]+=p2[r]*scale[r];
        }
    }
#pragma unroll
    for(int r=0;r<R;r++){
        int idrow=row+r;
        int i=down?idrow:(idrow%32)*(N/32)+idrow/32;
        float a=sum(acc[r]),c=sum(acc2[r]);
        if(lane==0){
            out[j*N+i]=down?a*rt->weights[j%T]:act(a);
            out[b*N+i]=down?c*bt->weights[b%T]:act(c);
        }
    }
}
