from pathlib import Path
import os
for four in [True,False]:
 s=Path('src/h17scan.cu').read_text()
 a=s.index('    __shared__ float V');b=s.index('    for(int i=0;',a)
 s=s[:a]+('    __shared__ float4 R[2*T][C/2];' if four else '    __shared__ float2 R[2*T][C/2],GB[2*T];')+'\n'+s[b:]
 a=s.index('            if(tid<T*C)');b=s.index('        }\n        if(!i)',a)
 s=s[:a]+'''            if(tid<T*C/2){
                int r=tid/(C/2), j=tid%(C/2), z=(p+r)*16+h;
                float2 v2=__half22float2(*reinterpret_cast<const half2*>(v+z*128+first+2*j));
'''+('''                R[dst+r][j]=make_float4(v2.x,v2.y,__expf(g[z]),b[z]);
            }
''' if four else '''                R[dst+r][j]=v2;
            }
            if(tid<T){
                int z=(p+tid)*16+h;
                GB[dst+tid]=make_float2(__expf(g[z]),b[z]);
            }
''')+s[b:]
 s=s.replace('float gate=G[t],',('auto u=R[t][c/2];float gate=u.z,beta=u.w,' if four else 'auto u=R[t][c/2],r=GB[t];float gate=r.x,beta=r.y,')).replace('V[t][c+p]','(p?u.y:u.x)').replace('*B[t]','*beta')
 s=s.replace('float scale,cudaStream_t stream)','float scale,int opt,cudaStream_t stream)')
 a=s.index('    scan4608<');b=s.index('    return cudaPeek')
 s=s[:a]+'    switch(opt){\n'+''.join(f'        case {u}:scan4608<2,8,{u}><<<dim3(16,16),64,0,stream>>>(q,k,v,g,b,state,out,scale);break;\n' for u in (2,4,8))+'        default:return -1;\n    }\n'+s[b:]
 (Path(os.environ['Y'])/('c1.cu' if four else 'c2.cu')).write_text(s)
