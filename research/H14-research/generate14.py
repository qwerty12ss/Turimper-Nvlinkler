"""Emit SM75 W13 or W2 experiments on stdout. Both public wrappers stay intact."""
from pathlib import Path
import argparse, hashlib, sys

SHA='b974be63a0a9c5e52c6014fe7934f4721ffc65265e826c3f2ba51eb286ab366f'
VARIANTS=('fix32','pair16','w2addr','fix32+w2addr','pair16+w2addr')
def w2addr(src):
    pairs=(
        ('  #pragma unroll Unroll',
         '  const U *wb=W+lane*8+start*2;\n  const unsigned short *sb=scale+g*8+start*2;\n  #pragma unroll Unroll'),
        ('W+j*(4*N)+lane*8+start*2','wb+j*(4*N)'),
        ('scale+(j>>3)*N+g*8+start*2','sb+(j>>3)*N'),
    )
    for before,after in pairs:
        if src.count(before)!=1:raise ValueError(before)
        src=src.replace(before,after)
    return src

def generate(src,variant):
    if hashlib.sha256(src.encode()).hexdigest()!=SHA:
        raise ValueError('Expected H12 R6 pairmix.cu')
    if variant not in VARIANTS:raise ValueError(variant)
    if variant=='w2addr':return w2addr(src)
    if variant.endswith('+w2addr'):return w2addr(generate(src,variant.split('+')[0]))
    if variant=='fix32':
        src=src.replace('for(int j=grp;j<128;j+=S){','for(int k=0;k<32;++k){int j=grp+k*S;')
        return src.replace('if((j&7)==grp)bs=load_scales<Mode>(scale+(j>>3)*512+g*8);',
                           'if((k&1)==0)bs=load_scales<Mode>(scale+(k>>1)*512+g*8);')
    if variant!='pair16':raise ValueError(variant)
    a=src.index(' uint4 bs;')
    b=src.index('\n}',a)
    # Keep FP4 as in R6. The FP8 code is specialized for 4 splits of K.
    body=' if constexpr (FP4) {\n'+src[a:b]+'''
 }else{
   static_assert(S==4 && Act==1);
   #pragma unroll 1
   for(int k=0;k<16;++k){
     int j=grp+8*k;
     uint4 bs=load_scales<Mode>(scale+k*512+g*8);
     U scales[4]={bs.x,bs.y,bs.z,bs.w};
     #pragma unroll
     for(int i=0;i<4;i++)scales[i]=mulh(scales[i],0x5c005c00u);
     uint4 q[2],v2[2];
     auto p=W+j*2048+lane*8;
     q[0]=load_weight<Mode>(p);
     q[1]=load_weight<Mode>(p+8192);
     v2[0]=load_weight<Mode>(p+4);
     v2[1]=load_weight<Mode>(p+8196);
     U x0[2],x1[2];
     #pragma unroll
     for(int n=0;n<2;++n){
       int l=j+4*n;
       x0[n]=load_input<Mode>(X+row*1024+l*8+pair);
       x1[n]=load_input<Mode>(X+row*1024+l*8+pair+4);
     }'''
    for n in range(2):
        for i in range(4):
            q='q' if i<2 else 'v2'
            lo,hi='xy' if i%2==0 else 'zw'
            body+=f'''
     {{
       U sc=scales[{i}],s0=twice(sc),s1=twice(sc>>16);
       U u={q}[{n}].{lo},v={q}[{n}].{hi};
       mma(c[{i}],de8(u<<8,s0),de8(v<<8,s1),x0[{n}]);
       mma(c[{i}],de8(u,s0),de8(v,s1),x1[{n}]);
     }}'''
    return src[:a]+body+'\n   }\n }'+src[b:]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('variant',choices=VARIANTS)
    a=p.parse_args()
    sys.stdout.write(generate(a.source.read_text(),a.variant))
