from pathlib import Path
src=Path('b6.cu').read_text()
a=src.index('            if(tid<T*C)');b=src.index('            if(tid<T)',a)
src=src[:a]+'''            #pragma unroll
            for(int u=tid;u<T*C;u+=W*32)
                V[dst+u/C][u%C]=__half2float(v[((p+u/C)*16+h)*128+first+u%C]);
'''+src[b:]
src=src[:src.index('#define RUN')]+'''#define RUN(W,T,U) scan4608<W,T,U><<<dim3(16,32/W),W*32,0,stream>>>(q,k,v,g,b,state,out,scale)
    switch(mode) {
'''+''.join(f'        case {w}{t}{u}: RUN({w},{t},{u});break;\n' for w in (1,2,4) for t in (4,8,16) for u in (4,8))+'''        default:return -1;
    }
    return cudaGetLastError();
}
'''
Path('b6t.cu').write_text(src)
src=src.replace('C=W*4','C=W*8').replace('c=2*(tid/16)','c=4*(tid/16)').replace('p<2;p++','p<4;p++').replace('[2]','[4]').replace('16,32/W','16,16/W')
a=src.index('            if(!lane)');b=src.index('        }\n    }',a)
src=src[:a]+'''            if(!lane){
                half2 *p=reinterpret_cast<half2*>(out+((i+x)*16+h)*128+col);
                p[0]=__floats2half2_rn(y[0]*scale,y[1]*scale);
                p[1]=__floats2half2_rn(y[2]*scale,y[3]*scale);
            }
'''+src[b:]
src=src.replace('state[off+128+16*j]=s[1][j];','''state[off+128+16*j]=s[1][j];
        state[off+256+16*j]=s[2][j];state[off+384+16*j]=s[3][j];''')
a=src.index('        case 144:');b=src.index('        default:')
src=src[:a]+''.join(f'        case {w}{u}: RUN({w},8,{u});break;\n' for w in (1,2,4) for u in (2,4))+src[b:]
Path('b7.cu').write_text(src)
