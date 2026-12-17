// Reversible 12-bit DFlash static projection protocol for storage in VRAM.
// Original BF16-loaded FP16 words multiply exactly by 8 on this checkpoint.
// Validation rejects any matrix for which the codec cannot round-trip every bit.
#include "../head14/head14.cu"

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
    const U* ptr=from+((m*16+row)*kt+chunk)*64+u;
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
    U* ptr=to+((m*16+row)*kt+chunk)*64+u;
    #pragma unroll
    for(int j=0;j<16;j++)ptr[4*j]=scaled(a[j],.125f);
}

// WIDE follows the exact P13 operand order. The alternative follows lane14's
// x-first HMMA schedule. Each K loop processes 128 successive features.
template<bool BIT,bool CG,int WARPS,bool WIDE,bool LATE,bool DIV>
__global__ void multiply15(const U* __restrict__ X,const U* __restrict__ W,
                 const T* __restrict__ metadata,const U* __restrict__ side,
                 H* __restrict__ Y,int n,int k){
    int lane=threadIdx.x&31,u=lane&3,g=lane>>2;
    int m=blockIdx.x*WARPS+threadIdx.x/32;
    int chunk=WIDE?m:m/2, role=WIDE?0:m&1;
    int c=chunk*16+g+role*8;
    F4 r={0,0,0,0};
    #pragma unroll 1
    for(int t=0;t<k/128;t++){
        int block=chunk*(k/128)+t;
        U p[12],q[12],a[16],b[16],x[16];
        const U* w=W+block*768+lane*4+role*384;
        const T* meta=metadata+block*16+g+role*8;
        U ma=meta[0],mb=0;
        if constexpr(WIDE)mb=meta[8];
        getpacket15<CG>(w,p);
        if constexpr(WIDE)getpacket15<CG>(w+384,q);
        #pragma unroll
        for(int j=0;j<16;j++)x[j]=X[(g*k+t*128)/2+4*j+u];
        restore15<BIT>(a,p,ma,side,u);
        if constexpr(WIDE)restore15<BIT>(b,q,mb,side,u);
        #pragma unroll
        for(int j=0;j<16;j++){
            U v=LATE?a[j]:scaled(a[j],.125f);
            U z=DIV?scaled(x[j],.00390625f):x[j];
            if constexpr(WIDE){
                U w=LATE?b[j]:scaled(b[j],.125f);
                mma(r,v,w,z);
            }else mma(r,z,0u,v);
        }
    }
    constexpr float s=LATE?.125f:1.f;
    if constexpr(WIDE){
        Y[2*u*n+c]=__float2half_rn(r.a*s);
        Y[2*u*n+c+8]=__float2half_rn(r.c*s);
        Y[(2*u+1)*n+c]=__float2half_rn(r.b*s);
        Y[(2*u+1)*n+c+8]=__float2half_rn(r.d*s);
    }else *reinterpret_cast<__half2*>(Y+g*n+8*m+2*u)=__floats2half2_rn(r.a*s,r.b*s);
}

extern "C" int pre15(int operation,int bit,const U* from,U* to,T* meta,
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
extern "C" int gemm15(int variant,const U* X,const U* W,const T* meta,const U* side,H* Y,
                      int n,int k,int late,int div,cudaStream_t stream){
    if(n%32||k%128||!n||!k||(late&&div))return -1;
#define G15(I,B,C,R,WIDE,L,DIV) case I: multiply15<B,C,R,WIDE,L,DIV><<<n/((WIDE?16:8)*R),32*R,0,stream>>>(X,W,meta,side,Y,n,k);break;
#define B15(I,B,L,DIV) \
        G15(I+0,B,false,1,true,L,DIV) \
        G15(I+1,B,true,1,true,L,DIV) \
        G15(I+2,B,false,2,true,L,DIV) \
        G15(I+3,B,true,2,true,L,DIV) \
        G15(I+4,B,false,1,false,L,DIV) \
        G15(I+5,B,true,1,false,L,DIV) \
        G15(I+6,B,false,2,false,L,DIV) \
        G15(I+7,B,true,2,false,L,DIV)
#define S15(L,DIV) switch(variant){B15(0,false,L,DIV) B15(8,true,L,DIV) default:return -1;}
    if(late)S15(true,false)
    else if(div)S15(false,true)
    else S15(false,false)
    return cudaPeekAtLastError();
}
