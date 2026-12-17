"""Group W2 slots by the low row-pair bits. Keep both mixed-format chains exact."""
from pathlib import Path
import hashlib,sys
from gen_words import variants as words,once

def settings(key):
    if key==111182:return 0,8
    for k,c,u in words(2):
        if k+20000==key:return c,u
    raise ValueError(f'not a supported W2 baseline {key}')
def variants():
    for form in range(4):
        for order in range(2):
            for prob in range(3):
                yield 730000+1000*form+100*order+10*prob,form,order,prob

def make(key):
    config,depth=settings(key)
    # Wide PRMT + eight prefetched probabilities spills on SM75. Preserve every
    # FMA and keep control at unroll 8, use 4 for affected candidates only.
    if key in (340138,340298):depth='(Fetch==1?4:8)'
    txt=Path('words_p.cu').read_text()
    h=txt[:txt.index('namespace w13{')]+txt[txt.index('namespace h2 {'):txt.index(' if(t<N*8){')]
    h=h.replace('namespace h2 {','namespace bank2 {')
    h=once(h,'template<int Pack,int Skip,int Depth,int Mode,int Config>',r'''
template<int Form>
__device__ __forceinline__ int location(int r,int g){
    const int pair=r>>4;
    if constexpr(Form==0)return (r&15)*64+pair*8+g;
    if constexpr(Form==1)return (r&15)*32+(g>>2)*16+pair*4+(g&3);
    return (r&15)*32+pair*8+g;
}

template<int Form,int Order,int Fetch>''')
    h=once(h,'grouped2(const Task*','bank2(const Task*')
    h=once(h,' constexpr int F=4,Warps=16,Wide=1,Shift=0;',
           f' constexpr int F=4,Warps=16,Shift=0,Pack=1,Skip=1,Mode=2,Config={config},Depth={depth};')
    h=once(h,' using Elem=typename std::conditional<Wide,float,half>::type;\n __shared__ Elem values[64][N];',r'''
 using Elem=typename std::conditional<Form==0,float,typename std::conditional<Form==1,float2,half2>::type>::type;
 __shared__ Elem values[Form==0?1024:512];
 __shared__ float cache[Fetch==2?64:1];
 if constexpr(Fetch==2)if(threadIdx.x<64)cache[threadIdx.x]=prob[threadIdx.x];''')
    h=once(h,'           const int p=tile.prev_g%H + (tile.start+j)*2*H;',r'''
           const int p=location<Form>(dst,lane>>2);''')
    a=h.index('           if constexpr(Wide){')
    b=h.index('           if(audit){',a)
    h=h[:a]+r'''           if constexpr(Form==0){
              values[p]=__half2float(x);
              values[p+32]=__half2float(y);
           }else if constexpr(Form==1){
              values[p]=make_float2(__half2float(x),__half2float(y));
           }else{
              values[p]=__halves2half2(x,y);
           }
'''+h[b:]
    h+=r'''
 constexpr bool Twice=Form==1||Form==2;
 if(t>=(Twice?64:128))return;

 const int side=t>>6;
 const int rp=Form==1?((t>>2)&3):((t>>3)&3);
 const int row=2*rp+((t>>5)&1);
 const int x=Form==1?(((t>>4)&1)*4+(t&3)):(t&7);
 // Reorder only the consumers. Each bank address remains unique per transaction.
 const int group=Order?(Form==1?(x&4)|((x&1)<<1)|((x>>1)&1):((x&1)<<2)|(x>>1)):x;
 const uint2 m=reinterpret_cast<const uint2*>(count+2)[row>>2];
 const unsigned keep=m.x>>(8*(row&3));
 const unsigned nv=m.y>>(8*(row&3));
 float ahead[8];
 if constexpr(Fetch==1){
    const float4 *p=reinterpret_cast<const float4*>(prob+row*8);
    const float4 a=p[0],b=p[1];
    ahead[0]=a.x;ahead[1]=a.y;ahead[2]=a.z;ahead[3]=a.w;
    ahead[4]=b.x;ahead[5]=b.y;ahead[6]=b.z;ahead[7]=b.w;
 }
 float a=0,b=0,c=0,d=0;
 #pragma unroll
 for(int j=0;j<8;j++){
    int r=row*8+j;
    if(keep&(1u<<j)){
       const int p=location<Form>(r,group);
       float f,g;
       if constexpr(Form==0)f=values[p+32*side];
       if constexpr(Form==1){
          float2 q=values[p];f=q.x;g=q.y;
       }
       if constexpr(Form==2){
          float2 q=__half22float2(values[p]);f=q.x;g=q.y;
       }
       if constexpr(Form==3){
          half2 q=values[p];f=__half2float(side?__high2half(q):__low2half(q));
       }
       if(nv&(1u<<j)){
          b=__fadd_rn(b,f);
          if constexpr(Twice)d=__fadd_rn(d,g);
       }else{
          float pr;
          if constexpr(Fetch==0)pr=prob[r];
          if constexpr(Fetch==1)pr=ahead[j];
          if constexpr(Fetch==2)pr=cache[r];
          a=__fmaf_rn(f,pr,a);
          if constexpr(Twice)c=__fmaf_rn(g,pr,c);
       }
    }
 }
 const int feature=n64*64+sub*2+(group&3)*16+(group>>2);
 half *dst=output+row*2048+feature;
 dst[side*8]=__hadd(__float2half_rn(a),__float2half_rn(b));
 if constexpr(Twice)dst[8]=__hadd(__float2half_rn(c),__float2half_rn(d));
}

extern "C" int bank2_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 const float*prob,half*output,half*audit,int key,cudaStream_t stream){
#define PICK(k,f,o,p) case k:bank2<f,o,p><<<128,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit);break
 switch(key){
'''
    h+=''.join('  PICK('+','.join(map(str,v))+');\n' for v in variants())
    h+=r''' default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
}
'''
    h+=f'extern "C" int bank2_control(){{return {key};}}\n'
    return h
if __name__=='__main__':
    key=int(sys.argv[1]) if len(sys.argv)>1 else 111182
    text=make(key)
    Path('bank2.cu').write_text(text)
    print('control',key,settings(key),'count',len(list(variants())),hashlib.sha256(text.encode()).hexdigest())
