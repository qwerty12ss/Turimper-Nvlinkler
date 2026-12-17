from pathlib import Path
src=Path(__file__).parent
import json
s=(src.parents[1]/'H11-tests/qsa/tail11.cu').read_text()
s=s.split('extern "C" int run11')[0]
s=s.replace('template<bool SHARD>', 'template<bool SHARD,int W,bool REG,bool QBUF,bool KBUF,bool SPEC>')
s=s.replace('const int base=base_ptr[0], past=base/4, lane=threadIdx.x;', '''const int warp=threadIdx.x/32;
    const int base=base_ptr[0], past=base/4, lane=threadIdx.x%32;
    if constexpr(SPEC)page=576;''')
s=s.replace('if(blockIdx.x<2) {','if(blockIdx.x<2) { if(warp)return;')
s=s.replace('const int i0=16*(int(blockIdx.x)-2);','''const int i0=16*((int(blockIdx.x)-2)*W+warp);
    if((i0-16*warp)>=stride || (i0-16*warp)>=past)return;
    __shared__ __align__(32) half qs[QBUF?32*136:1];
    if constexpr(QBUF){
        for(int u=threadIdx.x;u<32*16;u+=W*32)
            *reinterpret_cast<uint4*>(qs+(u/16)*136+8*(u%16))=*reinterpret_cast<const uint4*>(q+(u/16)*qh+8*(u%16));
        __syncthreads();q=qs;qh=136;qr=4*qh;
    }''')
s=s.replace('unsigned char storage[16*40*4];','unsigned char storage[(KBUF?16*136*2:REG?32:16*40*4)*W];')
s=s.replace('    wm::fragment<wm::accumulator','''    if constexpr(KBUF) {
        half* buf=reinterpret_cast<half*>(storage)+16*136*warp;
        #pragma unroll
        for(int z=lane;z<16*16;z+=32)
            *reinterpret_cast<uint4*>(buf+(z/16)*136+(z%16)*8)=*reinterpret_cast<const uint4*>(a+8*z);
        __syncwarp();a=buf;
    }
    wm::fragment<wm::accumulator''')
s=s.replace('wm::load_matrix_sync(x,a+i,128);','wm::load_matrix_sync(x,a+i,KBUF?136:128);')
s=s.replace('    __syncwarp();\n    auto *y=reinterpret_cast<float*>(storage);','''    if constexpr(REG){
        const int row=(lane/4)+(lane%2)*8;
        #pragma unroll
        for(int col=0;col<4;col++){
            int idx=4*(col%2);
            auto &accum=acc[col/2];
            float aa=fmaxf(accum.x[idx],0.f)+fmaxf(accum.x[idx+1],0.f);
            float bb=fmaxf(accum.x[idx+2],0.f)+fmaxf(accum.x[idx+3],0.f);
            float sum=((lane%2)?bb:aa)+__shfl_xor_sync(0xffffffff,(lane%2)?aa:bb,1);
            if(first+row<past)out[(col*2+(lane%4)/2)*stride+i0+row]=sum;
        }
        return;
    }
    __syncwarp();
    auto *y=reinterpret_cast<float*>(storage)+16*40*warp;''')
s+=r'''
extern "C" int run12(const half* q,const half* k,const int* t,const int* v,float* z,const half* keys,
                    const int* pos,const int* tree,int width,int qr,int qh,int kb,int page,int rank,int order,int id,cudaStream_t st) {
    if(page!=576 || width%16 || qr!=4*qh || qh%8 || kb%8 || rank < -1 || rank>1 || order!=0)return -1;
    switch(id){
'''
opts=[]
for w in (1,2,4,8):
    for reg,qs,ks,special in [(0,0,0,0),(0,0,0,1),(1,0,0,1),(1,1,0,1),(1,0,1,1),(1,1,1,1),(0,1,1,1)]:
        opt=f'{w},{reg},{qs},{ks},{special}'
        s+=f'case {len(opts)}: if(rank==-1)score11<false,{opt}><<<((width+{16*w-1})/{16*w})+2,{w*32},0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,{opt}><<<((width+{16*w-1})/{16*w})+2,{w*32},0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;\n'
        opts.append(opt)
s+='default: return -2;} return cudaPeekAtLastError();}\n'
(src/'qsa12.cu').write_text(s)
(src/'variants.json').write_text(json.dumps(opts))
