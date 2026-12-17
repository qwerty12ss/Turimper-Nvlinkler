from pathlib import Path
import os
q=Path(os.environ['Q']).read_text()
q=q[:q.index('}  // namespace')]+ '}  // namespace\n'
q='\n'.join(l for l in q.splitlines() if not l.startswith(('#include <torch/','#include <c10/')))
q="#include <cstdint>\n"+q
tail='''
extern "C" int run(int rows,int pages,int ps,int T,half*q,unsigned char*k,unsigned char*v,int*i,int*b,int*r,half*y,half*g,half*l,float*part,float*lse,int splits,cudaStream_t stream){
 qsa_sparse_paged_gqa_splitk_wmma_kernel<3,false><<<dim3(rows,1,splits),128,0,stream>>>(q,k,v,i,b,r,part,lse,y,g,l,.0625f*256.f,256.f,2048,256,ps*512,512,256,ps*512,512,256,T+1,pages,2048,256,2048,256,rows,pages,1,T,ps,pages,8,8,splits,(T+31)/32);
 return cudaPeekAtLastError();
}
'''
out=Path(os.environ['Y'])
(out/'d0.cu').write_text(q+tail)
for mode in [1,2,3,4,5]:
    code=q
    p=code.index('    for (int tile = split_id;')
    end=code.index('        // 2. WMMA',p)
    hdr=code[code.index('        const int n = tid >> 2;',p):code.index('        if ((tid&3)==0)',p)]
    def read(which):
        return '''
#pragma unroll
        for(int ii=0;ii<4;ii++){
            const int idx=ii^(tid&3);
            long long addr=(long long)phys*stride_w_block+(long long)off*stride_w_token+(long long)kv_head*stride_w_head+d0+idx*16;
            wvec[ii]=ok ? *reinterpret_cast<const uint4*>((const unsigned char*)w_cache+addr) : make_uint4(0,0,0,0);
        }
'''.replace('stride_w_',f'stride_{which}_').replace('wvec',which+'vec').replace('w_cache',which+'_cache')
    def put(which):
        return '''
#pragma unroll
        for(int ii=0;ii<4;ii++){
            const int idx=ii^(tid&3);
            uint4 u=wvec[ii];
            *reinterpret_cast<uint4*>(dst+idx*16)=expand75(u.x,u.y);
            *reinterpret_cast<uint4*>(dst+idx*16+8)=expand75(u.z,u.w);
        }
'''.replace('wvec',which+'vec')
    pro='''
    uint4 kvec[4],vvec[4];
    int phys,off;
    bool ok;
    const int n=tid>>2,d0=(tid&3)*64;
    half *dst=&KV_smem[n][d0];
    auto address=[&](int tile){
'''+hdr[hdr.index('        const int column'):].replace('const int off','off').replace('const int phys','phys').replace('const bool ok','ok')+'    };\n'
    pro+='    if(split_id<tile_end){address(split_id);'+read('k')+('' if mode==1 else read('v'))+'}\n'
    pro+='''    for (int tile = split_id; tile < tile_end; tile += NUM_SPLITS) {
        if constexpr (KV_FORMAT==3){
        if ((tid&3)==0)valid_smem[n]=ok;
'''+put('k')+('' if mode!=1 else read('v'))+'        __syncthreads();\n'
    pre='''        if(tile+NUM_SPLITS<tile_end){
            address(tile+NUM_SPLITS);
'''+read('k')+('' if mode==1 else read('v'))+'        }\n'
    if mode==1:pro+=pre
    code=code[:p]+pro+code[end:]
    a=code.index('        {\n          uint4 raw[4];',p)
    b=code.index('        // 3. online',a)
    code=code[:a]+put('v')+code[b:]
    if mode==2:
        i=code.index('        // 2. WMMA',p)
        code=code[:i]+'uint4 cur[4];\n#pragma unroll\nfor(int d=0;d<4;d++)cur[d]=vvec[d];\n'+pre+code[i:].replace('uint4 u=vvec[ii]','uint4 u=cur[ii]')
    if mode==3:code=code.replace('        // 3. online',pre+'        // 3. online',1)
    if mode==4:code=code.replace('        // 5. WMMA',pre+'        // 5. WMMA',1)
    if mode==5:
        code=code.replace('        // 2. WMMA','if(tile+NUM_SPLITS<tile_end)address(tile+NUM_SPLITS);\n        // 2. WMMA',1).replace('        // 3. online',pre.replace('address(tile+NUM_SPLITS);','')+'        // 3. online',1)
    (out/f'd{mode}.cu').write_text(code+tail)
run='''
extern "C" int prefill20(const half *q,const void*k,const void*v,const int *i,const int*b,const int*r,half*y,const half*g,float soft,float os,
long long qr,long long qh,long long kb,long long kt,long long kh,long long vb,long long vt,long long vh,long long ir,long long br,long long yr,long long yh,long long gr,long long gh,
int pages,int ps,int cols,cudaStream_t st) {
 qsa_sparse_paged_gqa_splitk_wmma_kernel<3,false><<<4608,128,0,st>>>(q,k,v,i,b,r,nullptr,nullptr,y,g,nullptr,soft,os,qr,qh,kb,kt,kh,vb,vt,vh,ir,br,yr,yh,gr,gh,4608,pages,1,2051,ps,cols,8,8,1,65);
 return cudaPeekAtLastError();
}
'''
# In format 3, initial LUT writes can still appear in the generated kernel.
run=run.replace('const half*g,float soft','const half*g,const half*lut,float soft').replace('y,g,nullptr,soft','y,g,lut,soft')
(out/'d3live.cu').write_text((out/'d3.cu').read_text().split('extern "C" int run')[0]+run)
