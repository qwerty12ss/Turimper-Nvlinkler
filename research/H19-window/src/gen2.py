from pathlib import Path
src=Path(__file__).resolve().parent
s=(src.parents[1]/'H12-short/kernels/pairmix.cu').read_text()
s=s[:s.index('namespace h13')]+s[s.index('namespace h2 {'):]
s=s.replace('template<int Pack,int Skip,int Depth,int Mode>','template<int Pack,int Skip,int Depth,int Mode,int NW,bool PREF,int LAYOUT>')
s=s.replace('__launch_bounds__(512,2)','__launch_bounds__(32*NW,(NW<=16?2:1))').replace('Warps=16','Warps=NW').replace('Tile<F,0> tile','Tile<F,LAYOUT> tile').replace('false,F,0,Depth,Mode','false,F,LAYOUT,Depth,Mode')
s=s.replace(' __syncthreads();\n if(t<N*8){',''' float prec[8]={}; uint2 bits2={};
 if constexpr(PREF){
   bits2=reinterpret_cast<const uint2*>(count+2)[((t/N)%8)>>2];
   #pragma unroll
   for(int j=0;j<8;j++)prec[j]=prob[(t/N%8)*8+j];
 }
 __syncthreads();
 if(t<N*8){''').replace('uint2 m=reinterpret_cast','uint2 m=PREF?bits2:reinterpret_cast').replace('__fmaf_rn(f,prob[r],a)','__fmaf_rn(f,PREF?prec[j]:prob[r],a)')
s=s[:s.index('#define PICK(k,p,s,d,m)')]+'''
#define PICK(k,w,pr,la) case k:grouped2<1,1,8,2,w,pr,la><<<128,w*32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit);break
 switch(key){
'''
for n in [8,9,10,11,12,14,15,16,17,18,20]:
 for p,l in [(0,0)]+([(1,0),(0,1)] if n in [12,16] else []):
    s+=f' PICK({n+p*100+l*200},{n},{p},{l});\n'
s+=''' default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
}
'''
(src/'w2.cu').write_text(s)
