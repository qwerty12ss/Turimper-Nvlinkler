"""Specialise W13's epilogue for the slot-5 winner. No other changes."""
import hashlib,json,sys
from pathlib import Path
from gen_words import once,variants as words
from gen_stripes import variants as stripes

def variants():
    for form in range(8):
        for reader in range(2):
            for sparse in range(2):
                swaps=(0,1) if form in (1,2,3,4) and reader==1 else (0,)
                for swap in swaps:
                    yield 710000+form*1000+reader*100+sparse*10+swap,form,reader,sparse,swap

def settings(key):
    # Every active13 binary preserves the packed 110001 activation layout.
    if key==110001:return (False,0,0,2,0,4)
    for k,c,u in words(13):
        if k+20000==key:return (False,0,0,2,c,u)
    for k,l,s,m,c,u in stripes():
        if k+50000==key:return (True,l,s,m,c,u)
    raise ValueError(f'not a supported paired baseline {key}')

def make(key):
    striped,layout,shared,mode,config,unroll=settings(key)
    file='stripes_p.cu' if striped else 'words_p.cu'
    h=Path(file).read_text()
    h=h[:h.index(' U bits=((lane&3)<2?task.lo:task.hi)')]
    h=h.replace('namespace w13{','namespace hactive{')
    if not striped:
        h=once(h,'template<int M,int Lay,int Filter,int Config,int Unroll>','template<int Form,int Reader,int Sparse,int Swap>')
        h=once(h,'constexpr int S=4,Mode=2,Act=1;',f'constexpr int S=4,Mode=2,Act=1,Shared=0,Config={config},Unroll={unroll};')
        h=once(h,'__global__ void words13(','__global__ void active13(')
        h=once(h,'template<int Form,int Reader,int Sparse,int Swap>',r'''struct Epi {
        int g;
        __device__ __forceinline__ Epi(int group):g(group){}
        __device__ __forceinline__ int segment(int i)const{return i;}
        __device__ __forceinline__ int group(int i)const{return g;}
};
template<int Form,int Reader,int Sparse,int Swap>''')
    else:
        h=once(h,'template<int Layout,int Shared,int Mode,int Config,int Unroll>',f'''using Epi=Position<{layout}>;
template<int Form,int Reader,int Sparse,int Swap>''')
        h=once(h,'constexpr int S=4,Act=1,M=0,Lay=0,Filter=0;',f'constexpr int S=4,Act=1,Layout={layout},Shared={shared},Mode={mode},Config={config},Unroll={unroll};')
        h=once(h,'__global__ void stripes13(','__global__ void active13(')
    h=once(h,'template<int Form,int Reader,int Sparse,int Swap>',r'''
// Address is in units of float2. 4 parts, 4 segments, 2 weight halves,
// 4 pairs of rows, 2 rows within a pair and 8 columns per segment.
template<int Form,int Swap>
__device__ __forceinline__ int address(int q,int side,int rp,int row,int g){
    if constexpr(Form<5){
        int i;
        if constexpr(Form==0)i=q*64+side*32+g*4+rp;
        if constexpr(Form==1)i=q*64+side*32+rp*8+g;
        if constexpr(Form==2)i=rp*64+side*32+q*8+g;
        if constexpr(Form==3)i=rp*64+q*16+side*8+g;
        if constexpr(Form==4)i=side*128+q*32+rp*8+g;
        return i*2+(row^(q&Swap));
    }
    if constexpr(Form==5)return rp*128+row*64+side*32+q*8+g;
    if constexpr(Form==6)return q*128+rp*32+row*16+side*8+g;
    if constexpr(Form==7)return side*256+rp*64+row*32+q*8+g;
}

template<int Form,int Reader,int Sparse,int Swap>''')
    h+=r'''
 // A lane owns one pair of input rows, two channels in each of four segments.
 // The high and low halves of one flag word refer to these two input rows.
 const int rp=lane&3, wside=tid>>5;
 const U bits=((rp<2?task.lo:task.hi)>>(16*(rp&1)))&65535u;
 __shared__ __align__(16) float2 buf[4][512];
 Epi writer(lane>>2);
 #pragma unroll
 for(int q=0;q<4;q++){
    const int seg=(Shared&&!four)?writer.segment(q):q;
    const int gr=(Shared&&!four)?writer.group(q):(lane>>2);
    const float2 a=make_float2(c[q][0],c[q][2]),b=make_float2(c[q][1],c[q][3]);
    if constexpr(Form<5){
        if(!Sparse||bits){
            int index=address<Form,0>(seg,wside,rp,0,gr);
            float4 ab=(Swap&&(seg&1))?make_float4(b.x,b.y,a.x,a.y):make_float4(a.x,a.y,b.x,b.y);
            *reinterpret_cast<float4*>(&buf[part][index])=ab;
        }
    }else{
        if(!Sparse||(bits&255))buf[part][address<Form,0>(seg,wside,rp,0,gr)]=a;
        if(!Sparse||(bits>>8))buf[part][address<Form,0>(seg,wside,rp,1,gr)]=b;
    }
 }
 __syncthreads();
 // Reader 1 places all 32 result pairs of the same row in a single warp.
 const int seg=Reader?(lane>>3):part;
 const int gr=Reader?(lane&7):(lane>>2);
 const int pair=Reader?part:rp;
 const int side=wside;
 const int rowidx=2*pair+side;
 U sel=((rowidx<4?task.lo:task.hi)>>(8*(rowidx&3)))&255u;
 if(!sel)return;
 const int ig=address<Form,Swap>(seg,0,pair,side,gr);
 const int iu=address<Form,Swap>(seg,1,pair,side,gr);
 float4 sum;
 #pragma unroll
 for(int z=0;z<4;z++){
    float2 g=buf[z][ig],u=buf[z][iu];
    float4 v=make_float4(g.x,g.y,u.x,u.y);
    sum=z==0?v:plus4(sum,v);
 }
 Epi reader(gr);
 const int col=(!Shared&&!four)?reader.segment(seg)*16+reader.group(seg):seg*16+gr;
 const int base=64*(blockIdx.x%4)+col;
 do {
    const int r=rowidx*8+__ffs(sel)-1;
    finish<0>(sum.x,sum.z,alpha,base,r,act,raw,table);
    finish<0>(sum.y,sum.w,alpha,base+8,r,act,raw,table);
    sel&=sel-1;
 }while(sel);
}
extern "C" int active13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,f,r,s,w) case k:active13<f,r,s,w><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
'''
    h+=''.join('  PICK('+','.join(map(str,v))+');\n' for v in variants())
    h+=r''' default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
}
'''
    h+=f'extern "C" int active13_control(){{return {key};}}\n'
    return h

if __name__=='__main__':
    key=int(sys.argv[1]) if len(sys.argv)>1 else 110001
    text=make(key)
    Path('active13.cu').write_text(text)
    print('control',key,settings(key),'count',len(list(variants())),hashlib.sha256(text.encode()).hexdigest())
