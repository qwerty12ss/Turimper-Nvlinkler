from pathlib import Path
src=Path(__file__).parent
s=(src/'w2.cu').read_text().split('#define PICK')[0]
s=s.replace('namespace h2 {','''namespace j19 {
__device__ __forceinline__ half logistic(half x){
 return __float2half_rn(1.f/(1.f+expf(-__half2float(x))));
}
__global__ void pointwise(const half* gate,const half* shared,const half* result,half* output){
 int i=blockIdx.x*128+threadIdx.x;
 output[i]=__hadd_rn(__hmul_rn(logistic(gate[i/2048]),shared[i]),result[i]);
}
__global__ void checkSig(const half* x,half* out){int i=blockIdx.x*128+threadIdx.x;out[i]=logistic(x[i]);}
extern "C" int exhaustive(const half*input,half*output,cudaStream_t stream){
 checkSig<<<512,128,0,stream>>>(input,output);return cudaPeekAtLastError();
}
''')
s=s.replace('bool PREF,int LAYOUT>','bool PREF,int LAYOUT,int EARLY>')
s=s.replace('half* output,half* audit){','half* output,half* audit,const half* gate,const half* shared){')
s=s.replace(' __syncthreads();\n if(t<N*8){',''' int ix=t%N;
 int u=(t/N%8)*2048+n64*64+sub*H+(ix/H)*8+ix%H;
 half gate0,share0;
 if constexpr(EARLY) {
   gate0=gate[t/N%8];
   share0=shared[u];
 }
 __syncthreads();
 if(t<N*8){''')
s=s.replace('output[row*2048+feature]=__hadd(__float2half_rn(a),__float2half_rn(b));','''half z=__hadd_rn(__float2half_rn(a),__float2half_rn(b));
   if constexpr(!EARLY){gate0=gate[row];share0=shared[u];}
   output[row*2048+feature]=__hadd_rn(__hmul_rn(logistic(gate0),share0),z);''')
s=s.replace('int paired2(', 'int joined(const half*gate,const half*shared,half*result,')
s+='''
#define RUN(v,p) grouped2<1,1,8,2,16,p,0,v><<<128,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit,gate,shared)
 switch(key){
  case 1:RUN(0,false);break;
  case 2:RUN(1,false);break;
  case 3:pointwise<<<128,128,0,stream>>>(gate,shared,result,output);break;
  case 4:RUN(1,true);break;
  default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
}
'''
assert s.count('output[row*2048+feature]=__hadd_rn(__hmul_rn(logistic(gate0)')==1
(src/'join.cu').write_text(s)
