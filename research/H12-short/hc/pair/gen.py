from pathlib import Path
import json
home=Path(__file__).parent.resolve()
orig=home.parent/'next'
s=(orig/'alt.cu').read_text().split('extern "C" int rundn')[0]
start=s.index('        #pragma unroll\n        for(int j=0;j<3;j++){')
end=s.index('        #pragma unroll\n        for(int j=0;j<4;j++){',start)
s=s[:start]+'''        const U* base=W+wi+lane*3;
        uint2 tail;
        if constexpr(MODE&32){
            asm("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(tail.x),"=r"(tail.y):"l"(W+wi+768+lane));
        }
        #pragma unroll
        for(int j=0;j<3;j++){
            const U *h=base+256*j;
            uint4 lo=CG?readv(h):*reinterpret_cast<const uint4*>(h);
            uint4 hi=CG?readv(h+128):*reinterpret_cast<const uint4*>(h+128);
            p[4*j]=lo.x;p[4*j+1]=lo.y;p[4*j+2]=lo.z;p[4*j+3]=lo.w;
            q[4*j]=hi.x;q[4*j+1]=hi.y;q[4*j+2]=hi.z;q[4*j+3]=hi.w;
        }
        if constexpr(!(MODE&32)){
            if constexpr(CG)asm("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(tail.x),"=r"(tail.y):"l"(W+wi+768+lane));
            else tail=*reinterpret_cast<const uint2*>(W+wi+768+lane);
        }
        p[12]=tail.x;q[12]=tail.y;
'''+s[end:]
s=s.replace('LATE=(MODE&2)','LATE=(MODE&2)')
s+='''
extern "C" int rundn(const F*x,const F*w,F*o,int n,int v,int parts,cudaStream_t st){
    if(parts!=8 || (n!=256 && n!=272))return -1;
    switch(v){
'''
opts={'down':[],'up':[]}
for m in [3,2,7,6,11,10,35,39]:
    for order in [1,3]:
        i=len(opts['down'])
        opts['down'].append([m,order,1])
        s+=f'case {i}: down<{m},true,8,{order},1><<<n/2,32,0,st>>>(x,w,o,n);break;\n'
s+='''
    default:return -1;}
    return cudaGetLastError();
}
extern "C" int runup(const F*x,const F*w,const F*xn,F*out,F*g,float*p,int v,cudaStream_t st){
    switch(v){
'''
for m in [7,6,3,2,35,39]:
    for warps in (1,2,4):
        i=len(opts['up'])
        opts['up'].append(['up4',m,1,warps])
        def call(audit):
            tag=f'up4<true,{audit},{m+16},{warps}>'
            return f'{tag}<<<{512//warps},{32*warps},0,st>>>(x,w,xn,out,g,p);'
        s+=f'case {i}: if(g){call("true")}else {call("false")}break;\n'
s+='''
    default:return -1;}
    return cudaGetLastError();
}
'''
codec=(orig/'channel.cu').read_text()
c=codec[codec.index('template<bool UNPACK>'):codec.index('struct F4')]+codec[codec.index('extern "C" int p13codec'):codec.index('extern "C" int p13(')]
c=c.replace('int pi=at(m,kg,k,L)+b*13*32;', 'int pi=at(m,kg,k,L);').replace('loc(pi,L,i)','i==12 ? pi+768+L+b : pi+L*3+256*(i/4)+128*b+i%4')
s+=c
(home/'pair.cu').write_text(s)
(home/'modes.json').write_text(json.dumps(opts))
