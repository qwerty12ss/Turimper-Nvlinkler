import os
from pathlib import Path
src=(Path(os.environ['D'])/'src/scan.cu').read_text()
s=src.replace('int T,int U>', 'int T,int U,int E>')
s=s.replace('    __shared__ uint4 Q','''    float init=__expf(g[h]);
    #pragma unroll
    for(int j=0;j<8;j++){
        #pragma unroll
        for(int p=0;p<2;p++)s[p][j]=__fmul_rn(init,s[p][j]);
    }
    __shared__ uint4 Q''')
s=s.replace('G[2*T],B','G[2*T+2],B').replace('G[dst+tid]=__expf(g[(p+tid)*16+h]);','G[dst+dst/T+tid]=__expf(g[(p+tid)*16+h]);')
s=s.replace('            if(tid<T) {','''            if(tid==T)G[dst+dst/T+T]=p+T<4608?__expf(g[(p+T)*16+h]):1.f;
            if(tid<T) {''')
s=s.replace('float gate=G[t],delta','float ng=G[t+(i&T)/T+1],gate=G[t+(i&T)/T],delta').replace('gate*s[p][j]','s[p][j]')
s=s.replace('                    carry[p]+=s[p][j]*next.x[j];','''                    carry[p]+=s[p][j]*next.x[j];
                    if constexpr(E==1)s[p][j]=__fmul_rn(ng,s[p][j]);''')
s=s.replace('                    float f=__shfl_xor_sync', '''                    if constexpr(E==2){
                        int idx=d==8?0:(d==4?2:(d==2?4:6));
                        s[p][idx]=__fmul_rn(ng,s[p][idx]);
                        s[p][idx+1]=__fmul_rn(ng,s[p][idx+1]);
                    }
                    float f=__shfl_xor_sync''')
s=s.replace('float scale,cudaStream_t stream)','float scale,int opt,cudaStream_t stream)')
a=s.index('    scan4608<');b=s.index('    return cudaPeek')
s=s[:a]+'    switch(opt){\n'+''.join(f'        case {e*10+u}:scan4608<2,8,{u},{e}><<<dim3(16,16),64,0,stream>>>(q,k,v,g,b,state,out,scale);break;\n' for e in (1,2) for u in (2,4,8))+'        default:return -1;\n    }\n'+s[b:]
Path('src/early.cu').write_text(s)
