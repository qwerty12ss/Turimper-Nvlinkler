// Reversible 12-bit DFlash static projection protocol for storage in VRAM.
// Original BF16-loaded FP16 words multiply exactly by 8 on this checkpoint.
// Validation rejects any matrix for which the codec cannot round-trip every bit.
#include "head14/head14.cu"

D U spread15(U base){return base*0x00010001u;}
D uint4 load128(const U* ptr,bool bypass){
    uint4 p;
    if(bypass){
        asm("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":
            "=r"(p.x),"=r"(p.y),"=r"(p.z),"=r"(p.w):"l"(ptr));
    }else p=*reinterpret_cast<const uint4*>(ptr);
    return p;
}

template<bool CG>
D void getpacket15(const U* ptr,U (&p)[12]){
    #pragma unroll
    for(int q=0;q<3;q++){
        uint4 v=load128(ptr+128*q,CG);
        p[4*q]=v.x;p[4*q+1]=v.y;p[4*q+2]=v.z;p[4*q+3]=v.w;
    }
}

template<bool BIT>
D void restore15(U (&a)[16],const U (&p)[12],U base,const U* side,int u){
    decode(a,p);
    if(!(base&0x8000)){
        U d=spread15(base);
        #pragma unroll
        for(int j=0;j<16;j++)a[j]+=d;
    }else{
        int id=(base&0x7fff)*4+u;
        if constexpr(BIT){
            U bits=side[id];
            #pragma unroll
            for(int j=0;j<16;j++)
                a[j]|=((bits>>(2*j)&1u)<<14)|((bits>>(2*j+1)&1u)<<30);
        }else{
            #pragma unroll
            for(int j=0;j<4;j++){
                uint4 v=load128(side+id*16+4*j,false);
                a[j*4]=v.x;a[j*4+1]=v.y;a[j*4+2]=v.z;a[j*4+3]=v.w;
            }
        }
    }
}

template<bool BIT>
__global__ void store15(const U* from,U* to,T* meta,U* side,
                         U* count,int cap,int kt){
    int block=blockIdx.x, row=threadIdx.x>>2, u=threadIdx.x&3;
    int chunk=block%kt,m=block/kt;
    const U* ptr=from+(((kt==2)?((row/4)*2048+m*4+(row&3)):(m*16+row))*kt+chunk)*64+u;
    U a[16],p[12];
    int lo=32767,hi=0;
    bool ok=true;
    #pragma unroll
    for(int j=0;j<16;j++){
        U z=ptr[4*j];
        U x=scaled(z,8.f);
        ok&=!(x&0x00070007u) && scaled(x,.125f)==z;
        int even=x&0x7fff,odd=(x>>16)&0x7fff;
        lo=min(lo,min(even,odd));hi=max(hi,max(even,odd));
        a[j]=x;
    }
    #pragma unroll
    for(int k=2;k;k>>=1){
        lo=min(lo,__shfl_xor_sync(0xffffffffu,lo,k));
        hi=max(hi,__shfl_xor_sync(0xffffffffu,hi,k));
    }
    U base=max(0,hi-0x3ff8);
    bool escape=lo<int(base);
    if(!ok||hi>=0x7c00)atomicOr(count+1,1u);
    int slot=0;
    if(escape && !u)slot=atomicAdd(count,1u);
    slot=__shfl_sync(0xffffffffu,slot,0,4);
    if(escape && (slot>=cap||slot>=32768)){
        if(!u)atomicOr(count+1,2u);
        return;
    }
    if(!u)meta[block*16+row]=escape?(0x8000|slot):base;
    if(escape){
        int id=slot*4+u;
        if constexpr(BIT){
            U mask=0;
            #pragma unroll
            for(int j=0;j<16;j++){
                mask|=((a[j]>>14&1u)<<(2*j))|((a[j]>>30&1u)<<(2*j+1));
                a[j]&=KEEP;
            }
            side[id]=mask;
        }else{
            #pragma unroll
            for(int j=0;j<4;j++){
                *reinterpret_cast<uint4*>(side+id*16+j*4)=make_uint4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]);
            }
            #pragma unroll
            for(int j=0;j<16;j++)a[j]=0;
        }
    }else{
        U b=spread15(base);
        #pragma unroll
        for(int j=0;j<16;j++)a[j]-=b;
    }
    encode(p,a);
    U* dst=to+block*768+(threadIdx.x>>5)*384+(threadIdx.x&31)*4;
    write_packet(dst,p);
}

template<bool BIT>
__global__ void unpack15(const U* from,U* to,const T* meta,const U* side,int kt){
    int block=blockIdx.x, row=threadIdx.x>>2, u=threadIdx.x&3;
    int chunk=block%kt,m=block/kt;
    U a[16],p[12];
    U b=meta[block*16+row];
    read_packet(from+block*768+(threadIdx.x>>5)*384+(threadIdx.x&31)*4,p);
    restore15<BIT>(a,p,b,side,u);
    U* ptr=to+(((kt==2)?((row/4)*2048+m*4+(row&3)):(m*16+row))*kt+chunk)*64+u;
    #pragma unroll
    for(int j=0;j<16;j++)ptr[4*j]=scaled(a[j],.125f);
}

extern "C" int pre19(int operation,int bit,const U* from,U* to,T* meta,
              U* side,U* count,int cap,int n,int k,cudaStream_t stream){
    if(n%16||k%128||!n||!k)return -1;
    int blocks=(n/16)*(k/128);
    if(operation==0){
        if(bit)store15<true><<<blocks,64,0,stream>>>(from,to,meta,side,count,cap,k/128);
        else store15<false><<<blocks,64,0,stream>>>(from,to,meta,side,count,cap,k/128);
    }else{
        if(bit)unpack15<true><<<blocks,64,0,stream>>>(from,to,meta,side,k/128);
        else unpack15<false><<<blocks,64,0,stream>>>(from,to,meta,side,k/128);
    }
    return cudaPeekAtLastError();
}
struct Spec19 { U* w; T* meta; U* mask; U* status; int n,k,cap; };
extern "C" int batch19(int unpack,const Spec19* specs,int count,U* tmp,cudaStream_t st){
 for(int i=0;i<count;i++){
    auto a=specs[i];
    int rc=pre19(unpack,1,a.w,tmp,a.meta,a.mask,a.status,a.cap,a.n,a.k,st);
    if(rc)return rc;
    size_t bytes=a.n*a.k*2;
    rc=cudaMemcpyAsync(a.w,tmp,unpack?bytes:bytes*3/4,cudaMemcpyDeviceToDevice,st);
    if(rc)return rc;
 }
 return 0;
}
