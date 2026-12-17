from pathlib import Path
import hashlib
src=Path('../rt-inference-20261216/src/test-b.cu').read_text()
s=src[:src.index('__global__ void truth')]+src[src.index('struct alignas(OPTIX'):src.index(' Params *par;')]+''' Rec saved;
 void init(bool fixed){
'''+src[src.index('   CUcontext cu;'):src.index('   lut=alloc')]+' }\n};\n'
s=s.replace('#include "split.h"','').replace('using T=lab13::Task;','').replace('__raygen__silu','__raygen__block')
s=s.replace('pc.pipelineLaunchParamsVariableName="params"','pc.pipelineLaunchParamsVariableName=fixed?nullptr:"params"').replace('f("build/rays.ptx")','f(fixed?"build/static.ptx":"build/rays.ptx")')
s=s.replace('g[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;','g[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;g[2].hitgroup.moduleAH=mod;g[2].hitgroup.entryFunctionNameAH="__anyhit__mask";')
s=s.replace('auto dr=alloc(3,rec);','saved=rec[0];auto dr=alloc(3,rec);')
Path('build/rt.h').write_text(s)
q=Path('../H12-short/qsa/qsa12.cu').read_bytes()
assert hashlib.sha256(q).hexdigest()=='b368bce170b3c278a101e6ec9ab1a27b9ae88ff74b82f37d1ddc53f409db37e8'
q=q.decode().split('extern "C" int run12')[0]
a=q.index('template<bool SHARD')
base=q[a:]
mod=base.replace('bool SPEC>','bool SPEC,int Filter>').replace('void score11(', 'void masked(')
mod=mod.replace('int rank,int order){','int rank,int order,const float4* meta,const float4* planes,const unsigned* masks){')
idx=mod.index('    __shared__ __align__(32) half qs')
mod=mod[:idx]+'''
    int b=blockIdx.x-2, tid=threadIdx.x;
    bool keep;
    if constexpr(Filter==1){
      float4 r=meta[b];bool flag=false;
      if(tid<120){float4 p=planes[tid];flag=fmaf(r.x,p.x,fmaf(r.y,p.y,r.z))+0.00015f>=p.z;}
      keep=__syncthreads_or(flag);
    }else if constexpr(Filter==2){
      keep=masks[b]!=0;
    }else if constexpr(Filter==3){
      bool flag=tid<120 && (masks[(b>>5)*120+tid]&(1u<<(b&31)));
      keep=__syncthreads_or(flag);
    }else{
      bool flag=tid<120 && (masks[(b>>5)*120+tid]&(1u<<(b&31)));
      keep=__syncthreads_or(flag);
      if(!keep){
        float4 r=meta[b];bool ok=false;
        if(tid<120){float4 p=planes[tid];ok=fmaf(r.x,p.x,fmaf(r.y,p.y,r.z))+0.00015f>=p.z;}
        keep=__syncthreads_or(ok);
      }
    }
    if(!keep){
      reinterpret_cast<float4*>(out+(tid/16)*stride+64*b)[tid&15]=make_float4(0.f,0.f,0.f,0.f);
      return;
    }
'''+mod[idx:]
Path('build/score.h').write_text(q+'\n'+mod)
