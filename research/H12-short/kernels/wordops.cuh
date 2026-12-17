// Bit-preserving SM75 integer unpack helpers. No saturation or arithmetic approximation.
namespace wordops {
using U=unsigned;
template<int Mask>
__device__ __forceinline__ U perm(U value) {
    U out;
    // PTX generic form. Selectors 8..f emit the sign of the byte into all 8 bits.
    asm("prmt.b32 %0,%1,0,%2;" : "=r"(out): "r"(value),"n"(Mask));
    return out;
}
template<int High,int Config>
__device__ __forceinline__ U raw(U bits){
    if constexpr(Config&(1<<High)){
        const U ext=perm<High?0xb391:0xa280>(bits);
        return (ext<<7)&0xbf80bf80u;
    }else{
        const U x=High?bits:bits<<8;
        return (x&0x80008000u)|((x&0x7f007f00u)>>1);
    }
}
template<int High,int Config>
__device__ __forceinline__ U fp8scale(U packed){
    if constexpr(Config&4)return perm<High?0x3232:0x1010>(packed);
    if constexpr(High)packed>>=16;
    return (packed&0xffff)*65537u;
}
template<int High,int Config>
__device__ __forceinline__ U nvscale(U b){
    if constexpr(Config&8)return perm<High?0x4242:0x4040>(b)<<7;
    if constexpr(High)b>>=16;
    return (b&255)*0x00800080u;
}
__global__ void audit(U* out) {
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    U x=(i&255)|((i>>8)<<16);
    x|=((~x)&0x00ff00ffu)<<8;
    U sc=i|((i^0xffffu)<<16);
    out[0*65536+i]=raw<0,15>(x);
    out[1*65536+i]=raw<1,15>(x);
    out[2*65536+i]=fp8scale<0,15>(sc);
    out[3*65536+i]=fp8scale<1,15>(sc);
    out[4*65536+i]=nvscale<0,15>(x);
    out[5*65536+i]=nvscale<1,15>(x);
    out[6*65536+i]=nvscale<0,15>(x>>8);
    out[7*65536+i]=nvscale<1,15>(x>>8);
}
extern "C" int audit_words(U*out,cudaStream_t stream){
    audit<<<256,256,0,stream>>>(out);
    return cudaPeekAtLastError();
}
}
