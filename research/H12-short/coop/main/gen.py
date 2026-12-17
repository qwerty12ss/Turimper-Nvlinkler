from pathlib import Path
import os,json,hashlib
here=Path(__file__).parent.resolve()
orig=Path(os.environ['b'])/'coop75.cu'
s=orig.read_text()
(here/'base.sha256').write_text(hashlib.sha256(s.encode()).hexdigest())
s=s[:s.index('extern "C" int cooperative')]
i=s.index('__device__ __forceinline__ void unpack')
j=s.index('struct Args')
s=s[:i]+'''
template<bool VEC>
__device__ __forceinline__ void unpack(uint4 bytes,half *dst){
    const u32 words[]={bytes.x,bytes.y,bytes.z,bytes.w};
    #pragma unroll
    for(int u=0;u<2;u++){
        u32 res[4];
        #pragma unroll
        for(int i=0;i<4;i++){
            u32 parts=__byte_perm(words[2*u+i/2],0,(i&1)?0x4342:0x4140);
            res[i]=((parts&0x007f007f)<<7)|((parts&0x00800080)<<8);
            if constexpr(!VEC) reinterpret_cast<u32*>(dst)[4*u+i]=res[i];
        }
        if constexpr(VEC) reinterpret_cast<uint4*>(dst)[u]=make_uint4(res[0],res[1],res[2],res[3]);
    }
}
template<bool CG>
__device__ __forceinline__ uint4 load4(const uint8_t* src, long long addr,int off){
    uint4 bytes=make_uint4(0,0,0,0);
    if(addr>=0){
        auto p=reinterpret_cast<const uint4*>(src+addr+off);
        if constexpr(CG) asm("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(bytes.x),"=r"(bytes.y),"=r"(bytes.z),"=r"(bytes.w) : "l"(p));
        else bytes=__ldg(p);
    }
    return bytes;
}
''' + s[j:]
s=s.replace('__global__ void __launch_bounds__','''
template<bool SPEC>
__device__ __forceinline__ long long addr(Args a,const int* ids,int t,int hi){
    int page_size=SPEC?2304:a.page_size;
    int logical=t<hi?ids[t]:-1;
    if(logical>=0 && logical/page_size<a.table_len){
        int page=a.pages[logical/page_size];
        if(page>=0 && page<a.page_count)
            return static_cast<long long>(page)*a.block_stride+(logical%page_size)*a.token_stride;
    }
    return -1;
}
struct Packet {uint4 key[2],val[2];bool valid;};
template<bool SPEC,bool CG>
__device__ __forceinline__ Packet fetch(Args a, const int *ids,int begin,int hi){
    const int tx=threadIdx.x,lane=tx%32;
    long long loc=addr<SPEC>(a,ids,begin+lane%16,hi);
    Packet p;
    p.valid=loc>=0;
    #pragma unroll
    for(int i=0;i<2;++i){
        int offset=16*(tx%16);
        long long shared=__shfl_sync(0xffffffff,loc,i*8+tx/16);
        p.key[i]=load4<CG>(a.k,shared,offset);
        p.val[i]=load4<CG>(a.v,shared,offset);
    }
    return p;
}
template<bool SPEC,bool VEC,int MODE,bool CG,bool QREG>
__global__ void __launch_bounds__''')
i=s.index('    for(int begin=lo;')
j=s.index('        float dot[4]',i)
s=s[:i]+'''
    Packet next;
    if constexpr(MODE>=2)next=fetch<SPEC,CG>(a,selected,lo,hi);
    u32 qr[8];
    if constexpr(QREG){
        __syncthreads();
        #pragma unroll
        for(int d=0;d<8;d++)qr[d]=pair_at(&tile.q[group][warp*64+d*8+2*sub]);
    }
    for(int begin=lo;begin<hi;begin+=16){
        bool valid;
        if constexpr(MODE==0){
            if(tx<16)tile.address[tx]=addr<SPEC>(a,selected,begin+tx,hi);
            __syncthreads();
            valid=tile.address[tx%16]>=0;
            #pragma unroll
            for(int j=tx;j<256;j+=128){
                int token=j/16,off=(j%16)*16;
                long long location=tile.address[token];
                unpack<VEC>(load4<CG>(a.k,location,off), &tile.k[token][off]);
                unpack<VEC>(load4<CG>(a.v,location,off), &tile.v[token][off]);
            }
        }else{
            if constexpr(MODE==1)next=fetch<SPEC,CG>(a,selected,begin,hi);
            valid=next.valid;
            #pragma unroll
            for(int i=0;i<2;i++){
                int token=tx/16+8*i, off=(tx%16)*16;
                unpack<VEC>(next.key[i], &tile.k[token][off]);
                unpack<VEC>(next.val[i], &tile.v[token][off]);
            }
            if constexpr(MODE==2)if(begin+16<hi)next=fetch<SPEC,CG>(a,selected,begin+16,hi);
        }
        __syncthreads();
''' + s[j:]
s=s.replace('pair_at(&tile.q[group][dim])','(QREG?qr[slice]:pair_at(&tile.q[group][dim]))')
s=s.replace('bool valid=tile.address[key]>=0;', 'if constexpr(MODE==3)if(begin+16<hi)next=fetch<SPEC,CG>(a,selected,begin+16,hi);')
s+='''
extern "C" int run(Args *a,int splits,int opt,cudaStream_t stream){
    if (opt>1 && a->page_size!=2304)return -1;
    switch(opt){
'''
options=[[0,v,0,0,0] for v in range(2)]+[[1,v,m,c,q] for q in range(2) for c in range(2) for m in range(4) for v in range(2)]
for i,opt in enumerate(options):
    s+=f'case {i}: coop<{",".join(map(str,opt))}><<<dim3(8,splits),128,0,stream>>>(*a);break;\n'
s+='''default:return -1;}
    return cudaPeekAtLastError();
}
'''
(here/'coop.cu').write_text(s)
(here/'options.json').write_text(json.dumps(options))
