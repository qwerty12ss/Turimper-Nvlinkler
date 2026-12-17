// H12 / reversible head-specific 12 bits plus one flag per 128 FP16 words.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U=unsigned;
using H=__half;
using T=uint16_t;
#define D __device__ __forceinline__
constexpr U KEEP=0xbff8bff8u,LOW=0x00070007u,HIGH=0x40004000u;
union H2 {__half2 h;U u;};
D U scaled(U v,float s){
    H2 p;p.u=v;
    p.h=__hmul2(p.h,__float2half2_rn(s));
    return p.u;
}
D void encode(U (&p)[12],U (&v)[16]){
    #pragma unroll
    for(int i=0;i<4;i++){
        U z=v[12+i];
        p[3*i+0]=(v[3*i+0]&KEEP)|((z>>3)&LOW)|((z<<2)&HIGH);
        p[3*i+1]=(v[3*i+1]&KEEP)|((z>>6)&LOW)|((z<<1)&HIGH);
        p[3*i+2]=(v[3*i+2]&KEEP)|((z>>9)&LOW)|((z>>1)&HIGH);
    }
}
D void decode(U (&v)[16],const U (&p)[12]){
    #pragma unroll
    for(int i=0;i<4;i++){
        U a=p[3*i+0],b=p[3*i+1],c=p[3*i+2];
        v[3*i+0]=a&KEEP;v[3*i+1]=b&KEEP;v[3*i+2]=c&KEEP;
        v[12+i]=((a&LOW)<<3)|((b&LOW)<<6)|((c&LOW)<<9)
               |((a&HIGH)>>2)|((b&HIGH)>>1)|((c&HIGH)<<1);
    }
}
// Reserve every physical three-row segment touched by one of the 512 editable D7 slots.
// There are 8192 physical segments and 6144 compressed segments. At most 512 are excluded.
__global__ void map14(const int *__restrict__ slots,int *__restrict__ offsets){
    __shared__ U mask[256];
    int lane=threadIdx.x;
    mask[lane]=0;
    __syncthreads();
    if(slots){
        #pragma unroll
        for(int i=0;i<512;i+=256){
            int frag=slots[lane+i]/3;
            atomicOr(mask+frag/32,1u<<(frag&31));
        }
    }
    __syncthreads();
    if(!lane){
        int spare=6144;
        for(int i=0;i<6144;i++){
            int frag=i;
            if((mask[i/32]>>(i&31))&1){
                while((mask[spare/32]>>(spare&31))&1)spare++;
                frag=spare++;
            }
            offsets[i]=frag*3072;
        }
    }
}
D int index(int row,int kg,int u,const int *off){
    int g=(row&7),role=(row>>3)&1;
    return off[(row/16)*4+kg/4]+((kg%4)*2+role)*384+(g*4+u)*4;
}
D void read_packet(const U *p,U (&x)[12]){
    #pragma unroll
    for(int i=0;i<3;i++){
        uint4 u=*reinterpret_cast<const uint4*>(p+i*128);
        x[i*4]=u.x;x[i*4+1]=u.y;x[i*4+2]=u.z;x[i*4+3]=u.w;
    }
}
D void write_packet(U *p,const U (&x)[12]){
    #pragma unroll
    for(int i=0;i<3;i++)
        *reinterpret_cast<uint4*>(p+i*128)=make_uint4(x[i*4],x[i*4+1],x[i*4+2],x[i*4+3]);
}
template<bool UPDATE,bool VALIDATE>
__global__ void recode(const U *__restrict__ from,U *__restrict__ to,T *__restrict__ meta,U *__restrict__ bad,
                       const int *__restrict__ slots,const int *__restrict__ ids,int *__restrict__ previous,const int *__restrict__ offsets){
    int slot=blockIdx.x;
    __shared__ int row;
    __shared__ U flags;
    if(threadIdx.x==0){
        if constexpr(UPDATE){
            int r=slots[slot],id=ids[r];
            row=previous[slot]==id?-1:r;
            previous[slot]=id;
        }else row=slot;
        flags=0;
    }
    __syncthreads();
    if(row<0)return;
    const int kg=threadIdx.x/4,u=threadIdx.x%4;
    int wi=(ids?ids[row]:row)*1024+kg*64+u;
    U data[16],p[12],hi=0,invalid=0;
    #pragma unroll
    for(int i=0;i<16;i++){
        U x=from[wi+4*i];
        data[i]=scaled(x,8.f);
        hi|=data[i]&HIGH;
        if constexpr(VALIDATE){
            invalid|=(data[i]&LOW)|(scaled(data[i],.125f)^x);
        }
    }
    hi|=__shfl_xor_sync(0xffffffffu,hi,1);
    hi|=__shfl_xor_sync(0xffffffffu,hi,2);
    if(hi){
        if(u==0)atomicOr(&flags,1u<<kg);
        #pragma unroll
        for(int i=0;i<16;i++){
            U x=data[i];
            data[i]=x-0x04000400u;
            if constexpr(VALIDATE){
                invalid|=data[i]&HIGH;
                invalid|=(x^data[i])&0x80008000;
            }
        }
    }
    if constexpr(VALIDATE){
        if(invalid)atomicAdd(bad,1u);
    }
    __syncthreads();
    if(to){
        encode(p,data);
        write_packet(to+index(row,kg,u,offsets),p);
        if(threadIdx.x==0)meta[row]=T(flags);
    }
}
__global__ void inflate(const U *__restrict__ from,const T *__restrict__ meta,U *__restrict__ to,const int *__restrict__ offsets){
    int row=blockIdx.x,kg=threadIdx.x/4,u=threadIdx.x%4;
    int wi=row*1024+kg*64+u;
    U p[12],r[16];
    read_packet(from+index(row,kg,u,offsets),p);
    decode(r,p);
    U shift=((meta[row]>>kg)&1u)*0x04000400u;
    #pragma unroll
    for(int i=0;i<16;i++)to[wi+4*i]=scaled(r[i]+shift,.125f);
}
struct F4 {float a,b,c,d;};
D void mma(F4 &r,U a,U b,U c){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(r.a),"+f"(r.b),"+f"(r.c),"+f"(r.d) : "r"(a),"r"(b),"r"(c));
}
template<bool LATE,bool BRANCH,int WARPS,bool TABLE>
__global__ void project(const U *__restrict__ X,const U *__restrict__ W,const T *__restrict__ flags,
                         H *__restrict__ Y,const int *__restrict__ offsets){
    int lane=threadIdx.x&31;
    int u=lane&3,g=lane>>2;
    int m=blockIdx.x*WARPS+threadIdx.x/32;
    int c=m*16+g;
    U ma=flags[c],mb=flags[c+8];
    int4 pages={};
    if(TABLE)pages=reinterpret_cast<const int4*>(offsets)[m];
    F4 r={0,0,0,0};
    #pragma unroll 1
    for(int t=0;t<16;t++){
        U p[12],q[12],a[16],b[16],x[16];
        int base=TABLE ? (t<8 ? (t<4?pages.x:pages.y) : (t<12?pages.z:pages.w)) : offsets[m*4+t/4];
        const U* w=W+base+(t%4)*768+lane*4;
        read_packet(w,p);
        read_packet(w+384,q);
        #pragma unroll
        for(int j=0;j<16;j++)x[j]=X[min(g,6)*1024+t*64+4*j+u];
        decode(a,p);decode(b,q);
        if(!BRANCH || __any_sync(0xffffffffu,((ma|mb)>>t)&1u)){
            U lo=((ma>>t)&1u)*0x04000400u;
            U hi=((mb>>t)&1u)*0x04000400u;
            #pragma unroll
            for(int j=0;j<16;j++){a[j]+=lo;b[j]+=hi;}
        }
        #pragma unroll
        for(int j=0;j<16;j++){
            U v=LATE?a[j]:scaled(a[j],.125f);
            U z=LATE?b[j]:scaled(b[j],.125f);
            mma(r,v,z,x[j]);
        }
    }
    constexpr float s=LATE?.125f:1.f;
    constexpr int n=24576;
    Y[2*u*n+c]=__float2half_rn(r.a*s);
    Y[2*u*n+c+8]=__float2half_rn(r.c*s);
    if(u<3){
        Y[(2*u+1)*n+c]=__float2half_rn(r.b*s);
        Y[(2*u+1)*n+c+8]=__float2half_rn(r.d*s);
    }
}
extern "C" int place14(int mode,const U *from,U *to,T *meta,U *bad,
                       const int *slots,const int *ids,int *previous,int *offsets,cudaStream_t stream){
    if(mode==0){
        map14<<<1,256,0,stream>>>(slots,offsets);
        recode<false,true><<<24576,64,0,stream>>>(from,to,meta,bad,nullptr,ids,nullptr,offsets);
    }
    else if(mode==1)inflate<<<24576,64,0,stream>>>(from,meta,to,offsets);
    else if(mode==2)recode<true,false><<<512,64,0,stream>>>(from,to,meta,nullptr,slots,ids,previous,offsets);
    else if(mode==3)recode<false,true><<<124160,64,0,stream>>>(from,nullptr,nullptr,bad,nullptr,nullptr,nullptr,nullptr);
    else return -2;
    return cudaGetLastError();
}
extern "C" int alias14(int id,const U *X,const U *W,const T *flags,H *Y,const int *offsets,cudaStream_t stream){
#define RUN(i,a,b,c,d) case i:project<a,b,c,d><<<1536/c,32*c,0,stream>>>(X,W,flags,Y,offsets);break;
#define BATCH(i,c,d) RUN(i,false,false,c,d) RUN(i+1,false,true,c,d) RUN(i+2,true,false,c,d) RUN(i+3,true,true,c,d)
    switch(id){
        BATCH(0,1,false)
        BATCH(4,2,false)
        BATCH(8,1,true)
        BATCH(12,2,true)
        default:return -1;
    }
    return cudaGetLastError();
}
