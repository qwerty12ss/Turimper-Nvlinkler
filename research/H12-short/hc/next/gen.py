from pathlib import Path
import os,json
d=Path(__file__).parent.resolve()
orig=(Path(os.environ['b'])/'mixed75/h/hc75.cu').read_text()
s=(d.parent/'fixed/hcx.cu').read_text().split('extern "C" int runup')[0]
s+=orig[orig.index('// Alternate single-warp tile'):orig.index('extern "C" int runup')]
s=s.replace('template<bool FP32,bool AUDIT>','template<bool FP32,bool AUDIT,int MODE,int W>')
s=s.replace('int tile=blockIdx.x, c=tile*4','int tile=blockIdx.x*W+threadIdx.x/32, c=tile*4')
s=s.replace('project<256,256,1>(f,x,w,tile,0,nullptr);','project<256,256,MODE>(f,x,w,tile,0,nullptr);')
s=s.replace('constexpr int unroll=(MODE<4?1:(MODE<8?2:(MODE<12?4:8)));','constexpr int unroll=((MODE&15)<4?1:((MODE&15)<8?2:((MODE&15)<12?4:8)));')
s=s.replace('for(int j=0;j<16;j++)xword[j]=X[(g*K+start+t*128)/2+4*j+u];','''for(int j=0;j<4;j++){
            if constexpr(MODE&16){
                uint4 v=reinterpret_cast<const uint4*>(X)[(t*4+j)*32+lane];
                xword[4*j]=v.x;xword[4*j+1]=v.y;xword[4*j+2]=v.z;xword[4*j+3]=v.w;
            }else{
                #pragma unroll
                for(int m=0;m<4;m++)xword[4*j+m]=X[(g*K+start+t*128)/2+4*(4*j+m)+u];
            }
        }''')
s=s.replace('template<int MODE,bool FP32,int PARTS>','template<int MODE,bool FP32,int PARTS,int ORDER,int W>')
s=s.replace('int tile=blockIdx.x, s=blockIdx.y;', '''int job=blockIdx.x*W+threadIdx.x/32;
  int chunks=n/16;
  int tile=job%chunks,s=job/chunks;
  if constexpr(ORDER==1){tile=job/8;s=job&7;}
  if constexpr(ORDER==2){s=(s+tile)&7;}
  if constexpr(ORDER==3){tile=job/8;s=(job+(tile&3)*2)&7;}''')
s=s.replace('+(threadIdx.x>>2)+8*(j/2)','+((threadIdx.x&31)>>2)+8*(j/2)')
s+='\nnamespace fin{\n'+(d.parent/'finish.cu').read_text().replace('l+row*256+col)', 'l+((col/32)*32+row*4+(col/2)%4)*8+2*((col/8)%4)+col%2)').replace('finish12(', 'finishx(')+'\n}\n'
s+='''
extern "C" int rundn(const F*x,const F*w,F*o,int n,int v,int parts,cudaStream_t st){
    if(parts!=8 || (n!=256 && n!=272))return -1;
    switch(v){
'''
opts={'down':[],'up':[]}
for m in [10,7,3]:
    for order in range(4):
        for warps in [1,2,4,8]:
            if warps>=4 and order>=2:continue
            i=len(opts['down'])
            opts['down'].append([m,order,warps])
            s+=f'case {i}: down<{m},true,8,{order},{warps}><<<n/2/{warps},{32*warps},0,st>>>(x,w,o,n);break;\n'
s+='''
    default:return -1;}
    return cudaGetLastError();
}
extern "C" int runup(const F*x,const F*w,const F*xn,F*out,F*g,float*p,int v,cudaStream_t st){
    switch(v){
'''
for kind in ['up','up4']:
    for m in [7,6,3,2,5]:
        for vec in (0,1):
            for warps in ([4] if kind=='up' else [1,2,4,8]):
                if kind=='up4' and m not in (7,6):continue
                i=len(opts['up'])
                opts['up'].append([kind,m,vec,warps])
                def call(audit):
                    tag=f'up<{m+16*vec},true,{audit}>' if kind=='up' else f'up4<true,{audit},{m+16*vec},{warps}>'
                    return f'{tag}<<<{512//warps},{32*warps},0,st>>>(x,w,xn,out,g,p);'
                s+=f'case {i}: if(g){call("true")}else {call("false")}break;\n'
s+='''
    default:return -1;}
    return cudaGetLastError();
}
'''
(d/'alt.cu').write_text(s)
(d/'modes.json').write_text(json.dumps(opts))
