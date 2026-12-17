from pathlib import Path
src=Path('fast.cu').read_text().replace('constexpr int C=W*2','constexpr int C=W*4').replace('const int c=tid/16','const int c=2*(tid/16)')
a=src.index('    float s[8]')
b=src.index('    __shared__',a)
src=src[:a]+'''    float s[2][8],carry[2]={};
    Eight key=convert8(k[lane]);
    #pragma unroll
    for(int j=0;j<8;j++) {
        #pragma unroll
        for(int p=0;p<2;p++) {
            s[p][j]=state[off+128*p+16*j];
            carry[p]+=s[p][j]*key.x[j];
        }
    }
    #pragma unroll
    for(int d=8;d;d/=2) {
        #pragma unroll
        for(int p=0;p<2;p++)carry[p]+=__shfl_xor_sync(~0u,carry[p],d,16);
    }

'''+src[b:]
a=src.index('            float gate=');b=src.index('extern "C"',a)
src=src[:a]+'''            float gate=G[t],delta[2],y[2]={};
            #pragma unroll
            for(int p=0;p<2;p++) {
                delta[p]=(V[t][c+p]-gate*carry[p])*B[t];
                carry[p]=0;
            }
            #pragma unroll
            for(int j=0;j<8;j++) {
                #pragma unroll
                for(int p=0;p<2;p++) {
                    s[p][j]=fmaf(key.x[j],delta[p],gate*s[p][j]);
                    y[p]+=s[p][j]*query.x[j];
                    carry[p]+=s[p][j]*next.x[j];
                }
            }
            key=next;
            #pragma unroll
            for(int d=8;d;d/=2) {
                #pragma unroll
                for(int p=0;p<2;p++) {
                    float r=__shfl_down_sync(~0u,y[p],d,16);
                    float f=__shfl_xor_sync(~0u,carry[p],d,16);
                    y[p]+=r; carry[p]+=f;
                }
            }
            if(!lane)*reinterpret_cast<half2*>(out+((i+x)*16+h)*128+col)=__floats2half2_rn(y[0]*scale,y[1]*scale);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        state[off+16*j]=s[0][j];state[off+128+16*j]=s[1][j];
    }
}
}
'''+src[b:]
src=src.replace('16,64/W','16,32/W').replace('int W,int T','int W,int T,int U').replace('unroll 4','unroll U')
src=src[:src.index('#define RUN')]+'''#define RUN(W,U) scan4608<W,8,U><<<dim3(16,32/W),W*32,0,stream>>>(q,k,v,g,b,state,out,scale)
    switch(mode) {
        case 22: RUN(2,2);break;
        case 24: RUN(2,4);break;
        case 42: RUN(4,2);break;
        case 44: RUN(4,4);break;
        default:return -1;
    }
    return cudaGetLastError();
}
'''
Path('b6.cu').write_text(src)
