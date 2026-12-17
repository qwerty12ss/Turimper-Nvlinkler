from pathlib import Path
import os,json,hashlib
d=Path(__file__).parent.resolve()
orig=(Path(os.environ['b'])/'mixed75/h/hc75.cu').read_text()
p13=(d.parents[1]/'draftmath/p13/p13.cu').read_text()
s=orig[:orig.index('template<int K,int L')]+p13[:p13.index('template<bool UNPACK>')]
s+=p13[p13.index('D U read_cg'):p13.index('template<bool LATE, bool CG,int WARPS>')]
s+="""
template<int K,int L,int MODE,bool FP32>
D void project(Frag<FP32>& frag,const F * __restrict__ x,const F * __restrict__ w,int tile,int start, uint4 *sm) {
    constexpr bool CG=(MODE&1), LATE=(MODE&2);
    constexpr int unroll=(MODE<4?1:(MODE<8?2:(MODE<12?4:8)));
    const U* X=(const U*)x;
    const U* W=(const U*)w;
    int lane=threadIdx.x&31,u=lane&3,g=lane>>2;
    static_assert(FP32);
    #pragma unroll unroll
    for(int t=0;t<L/128;t++){
        int wi=at(tile,t+start/128,K,lane);
        U p[13],q[13],a[16],b[16],xword[16];
        #pragma unroll
        for(int j=0;j<3;j++){
            const U *h=W+loc(wi,lane,j*4);
            uint4 lo=CG?readv(h):*reinterpret_cast<const uint4*>(h);
            uint4 hi=CG?readv(h+416):*reinterpret_cast<const uint4*>(h+416);
            p[4*j]=lo.x;p[4*j+1]=lo.y;p[4*j+2]=lo.z;p[4*j+3]=lo.w;
            q[4*j]=hi.x;q[4*j+1]=hi.y;q[4*j+2]=hi.z;q[4*j+3]=hi.w;
        }
        p[12]=CG?read_cg(W+wi+384):W[wi+384];
        q[12]=CG?read_cg(W+wi+384+416):W[wi+384+416];
        #pragma unroll
        for(int j=0;j<16;j++)xword[j]=X[(g*K+start+t*128)/2+4*j+u];
        restore(p,a);restore(q,b);
        #pragma unroll
        for(int j=0;j<16;j++)frag.step(LATE?a[j]:scale(a[j],.125f),LATE?b[j]:scale(b[j],.125f),xword[j]);
    }
    if constexpr(LATE){
        #pragma unroll
        for(int j=0;j<4;j++)frag.c[j]=__fmul_rn(frag.c[j],.125f);
    }
}
"""
s+=orig[orig.index('template<int MODE,bool FP32,int PARTS>'):orig.index('// Alternate single-warp tile')].replace('MODE==2','false')
s+="""
extern "C" int runup(const F*x,const F*w,const F*xn,F*out,F*g,float*p,int v,cudaStream_t st){
#define UCASE(m) case m: if(g)up<m,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<m,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
    switch(v) {
""" + ''.join('UCASE('+str(i)+')' for i in range(8))+"""
    default:return -1;}
    return cudaGetLastError();
}
extern "C" int rundn(const F*x,const F*w,F*o,int n,int v,int parts,cudaStream_t st){
    if(parts!=8 || (n!=256 && n!=272))return -1;
#define DCASE(m) case m: down<m,true,8><<<dim3(n/16,8),32,0,st>>>(x,w,o,n);break;
    switch(v){
""" + ''.join('DCASE('+str(i)+')' for i in range(16))+"""
    default:return -1;}
    return cudaGetLastError();
}
"""
(d/'hcx.cu').write_text(s)
