// Decode four E2M1 nibbles to fp16 exactly. Every low byte is zero.
// PRMT selects a high byte, then sign bytes, then interleaves zeros.
__device__ __forceinline__ void four_exact(unsigned u,float* v) {
    unsigned code=__byte_perm(0x3e3c3800u,0x46444240u,u&0x7777);
    unsigned signs=__byte_perm(0,0x80808080u,(u>>1)&0x4444);
    unsigned z=code|signs;
    unsigned a=__byte_perm(z,0,0x1404), b=__byte_perm(z,0,0x3424);
    float2 l=__half22float2(*reinterpret_cast<half2*>(&a));
    float2 h=__half22float2(*reinterpret_cast<half2*>(&b));
    v[0]=l.x; v[1]=l.y; v[2]=h.x; v[3]=h.y;
}
template<bool down, bool packed, bool vector2>
__global__ void vec_expert(Bank bank,const Route* routes,const float* tmp,float* out,const Plan* plan,const U* scratch){
    constexpr int K=down?H:L,N=down?L:H;
    int b=blockIdx.x,j=blockIdx.y;
    const Route* rt=routes+j/T;
    int id=rt->ids[j%T],slot=plan->slot[j];
    int row=b*4+threadIdx.x/32,lane=threadIdx.x%32;
    const U* w=slot>=0?resident_page(bank.gpu,slot,2*BYTES):scratch+(-slot-1)*2*BYTES;
    w+=(down?BYTES:0)+row*(K/2);
    int scale_start=id*(2*BYTES/16)+(down?BYTES/16:0)+row*(K/32);
    const float* x=down?tmp+j*H:rt->x;
    float acc=0;
    #pragma unroll
    for(int g=lane;g<K/32;g+=32){
        uint4 a=reinterpret_cast<const uint4*>(w)[g];
        float f=__uint_as_float(exponent_at(bank.scale,scale_start+g)<<23);
        float v=0;
        #pragma unroll
        for(int y=0;y<4;y++){
            unsigned u=reinterpret_cast<unsigned*>(&a)[y];
            float vals[8],xv[8];
            if constexpr(packed){
                four_exact(u,vals);
                four_exact(u>>16,vals+4);
            } else {
                #pragma unroll
                for(int k=0;k<4;k++)unpack4(u>>(k*4),vals+k);
            }
            if constexpr(vector2 && down){
                #pragma unroll
                for(int i=0;i<2;++i){
                    float4 t=reinterpret_cast<const float4*>(x)[(y*2+i)*(K/32)+g];
                    xv[4*i]=t.x; xv[4*i+1]=t.y; xv[4*i+2]=t.z; xv[4*i+3]=t.w;
                }
            }else{
                #pragma unroll
                for(int k=0;k<8;k++)xv[k]=x[(y*8+k)*(K/32)+g];
            }
            #pragma unroll
            for(int k=0;k<8;k++)v=fmaf(vals[k],xv[k],v);
        }
        acc+=v*f;
    }
    acc=sum(acc);
    int output=vector2?((row%32)/4)*(N/32)*4+(row/32)*4+(row%4):(row%32)*(N/32)+row/32;
    if(lane==0)out[j*N+(down?row:output)]=down?acc*rt->weights[j%T]:act(acc);
}
