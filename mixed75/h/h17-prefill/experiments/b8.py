from pathlib import Path
src=Path('b6.cu').read_text().replace('int T,int U>', 'int T,int U,int X>').replace('float s[2][8],carry[2]={};','float s[2][8],carry[2]={},prev[2]={};')
start=src.index('            #pragma unroll\n            for(int j=0;j<8;j++) {',src.index('delta[2]'))
pos=src.index('                #pragma',start)
reduce='''                    #pragma unroll
                    for(int p=0;p<2;p++)prev[p]+=__shfl_down_sync(~0u,prev[p],d,16);'''
src=src[:start]+'''            if constexpr (!X){
                #pragma unroll
                for(int d=8;d;d/=2){
'''+reduce+'''
                }
            }
'''+src[start:pos]+'''                if constexpr (X){
                    if(j%2==0){
                        int d=8>>(j/2);
'''+reduce+'''
                    }
                }
'''+src[pos:]
src=src.replace('                    float r=__shfl_down_sync(~0u,y[p],d,16);','').replace('y[p]+=r; carry[p]+=f;','carry[p]+=f;')
pos=src.index('            if(!lane)')
src=src[:pos]+'''            if(!lane && i+x)*reinterpret_cast<half2*>(out+((i+x-1)*16+h)*128+col)=__floats2half2_rn(prev[0]*scale,prev[1]*scale);
            prev[0]=y[0];prev[1]=y[1];
        }
    }
    #pragma unroll
    for(int d=8;d;d/=2){
'''+reduce+'''
    }
    if(!lane)*reinterpret_cast<half2*>(out+(4607*16+h)*128+col)=__floats2half2_rn(prev[0]*scale,prev[1]*scale);
'''+src[src.index('    #pragma unroll\n    for(int j=0;',pos):]
src=src[:src.index('#define RUN')]+'''#define RUN(W,U,X) scan4608<W,8,U,X><<<dim3(16,32/W),W*32,0,stream>>>(q,k,v,g,b,state,out,scale)
    switch(mode){
'''+''.join(f'        case {w}{u}{x}: RUN({w},{u},{x});break;\n' for w in [2,4] for u in [2,4] for x in [0,1])+'''        default:return -1;
    }
    return cudaGetLastError();
}
'''
Path('b8.cu').write_text(src)
