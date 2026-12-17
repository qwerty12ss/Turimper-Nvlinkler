from pathlib import Path
src=Path('src/probe-v1.cu').read_text()
a=src.index('__global__ void forms')
b=src.index('__global__ void normalize')
fast=src[a:b].replace('void forms(', 'void shortform(').replace('float4 *tmp,float *low','float4 *p,float *low,float tail').replace('int s=blockIdx.x, row=s/15, mask=s%15+1,l=threadIdx.x;','int row=blockIdx.x, w=threadIdx.x/32, s=row*15+w, mask=w+1, l=threadIdx.x%32;')
fast=fast[:fast.index(' if(!l){tmp')]+'''
 __shared__ float vals[16];
 if(!l)vals[w]=val;
 __syncthreads();
 float limit=0.f;
 #pragma unroll
 for(int j=0;j<15;j++)limit=fmaxf(limit,vals[j]);
 if(!l){
  if(w==0)low[row]=limit;
  p[s]=(norm<1e-6f||limit<=guard)?make_float4(0,0,-10,0):make_float4(px/norm,py/norm,(limit-tail*rem-guard)/norm,0);
 }
}
'''
src=src[:b]+fast+src[b:]
src=src.replace('void prepare(){','void prepare(){shortform<<<8,480,0,st>>>(q,meta,seeds,planes,low,tail);}\n void oldprep(){')
src=src.replace('  if(name=="prepare")','  if(name=="old"){oldprep();name="inner";}\n  if(name=="prepare")')
src=src.replace(' if(out=="ncu"){',' if(out=="ncu"){')
src=src.replace(' cudaEvent_t a,b;C(cudaEventCreate(&a));','''
 if(out=="ncurt"){
   for(string id:{"512flat","512flat99","512random99"}){
     Work w;w.init(id,s,&normal,&fixed);
     cout<<"begin counters "<<id<<endl;
     for(string name:{"base","inline","crop","cert"}){
       w.run(name);C(cudaStreamSynchronize(s));
     }
   }
   return 0;
 }
 cudaEvent_t a,b;C(cudaEventCreate(&a));''')
src=src.replace('{"128flat","256flat","512flat","512medium","512tight","128random","256random","512random"}','{"128flat","256flat","512flat","512flat50","512flat90","512flat99","512medium","512medium90","512medium99","512tight","512tight50","512tight90","512tight99","512random","512random99"}')
src=src.replace('{"base","prepare","inline","inner","split","ready","RT","SBT","crop","cert","onlyCUDA","onlyRT","onlySBT","onlyCrop"}','{"base","prepare","old","inline","inner","split","ready","RT","SBT","crop","cert","onlyCrop"}')
src=src.replace('cpu-bound skip','cuda skip')
Path('src/probe.cu').write_text(src)
