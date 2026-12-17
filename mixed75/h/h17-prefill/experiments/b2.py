from pathlib import Path
src=Path('b1.cu').read_text()
a=src.index('  __shared__ float4 Q')
b=src.index('  #pragma unroll\n  for(int j=0;j<8;j++)state',a)
tail=src[src.index('      float gate='):b].replace('i+T==','i+8==')
src=src[:a]+'''
  __shared__ float4 Q[FP32?T:1][2][16],K[FP32?T:1][2][16];
  __shared__ uint4 Qh[FP32?1:T][16],Kh[FP32?1:T][16];
  __shared__ float V[T][C],G[T],B[T];
  for(int i=0;i<4608;i+=8){
    __syncthreads();
    for(int p=i==0?0:i+8;p<=i+8 && p<4608;p+=8) {
      int start=p&8;
      if(tid<128) {
        int u=tid/16, t=start+u;
        uint4 aq=reinterpret_cast<const uint4*>(q)[(p+u)*128+lane];
        uint4 ak=reinterpret_cast<const uint4*>(k)[min(p+u+1,4607)*128+lane];
        if constexpr(FP32){
          Vec a=unpack(aq),z=unpack(ak);
          Q[t][0][lane]=a.lo; Q[t][1][lane]=a.hi;
          K[t][0][lane]=z.lo; K[t][1][lane]=z.hi;
        }else{Qh[t][lane]=aq;Kh[t][lane]=ak;}
      }
      if(tid<8*C)V[start+tid/C][tid%C]=__half2float(v[((p+tid/C)*16+h)*128+first+tid%C]);
      if(tid<8){ G[start+tid]=__expf(g[(p+tid)*16+h]); B[start+tid]=b[(p+tid)*16+h]; }
    }
    if(!i)__syncthreads();
    #pragma unroll U
    for(int x=0;x<8;x++){
      int t=(i&8)+x;
      Vec a,z;
      if constexpr(FP32){
        a={Q[t][0][lane],Q[t][1][lane]};z={K[t][0][lane],K[t][1][lane]};
      }else{a=unpack(Qh[t][lane]);z=unpack(Kh[t][lane]);}
''' +tail.replace('((i+t)*','((i+x)*')+src[b:]
src=src.replace('int W,int U','int W,int U,bool FP32').replace('LAUNCH(W,U) sweep<W,U>','LAUNCH(W,U,F) sweep<W,U,F>')
src=src[:src.index('    case 84:')]+''.join(f'    case {f}{w}{u}: LAUNCH({w},{u},{f-1}); break;\n' for f in (1,2) for w in (4,8) for u in (2,4))+src[src.index('    default:'):]
Path('b2.cu').write_text(src)
