from pathlib import Path
q=Path('../H19-window/src/qsa.cu').read_text().split('extern "C" int run12')[0]
q=q.replace('int rank,int order){','int rank,int order,const unsigned* masks){')
i=q.index('    const int first=first0')
q=q[:i]+'''    if(!masks[blockIdx.x-2]){
       reinterpret_cast<float4*>(out+(threadIdx.x/16)*stride+left)[threadIdx.x%16]=make_float4(0.f,0.f,0.f,0.f);
       return;
    }
'''+q[i:]
Path('src/masked.h').write_text(q)
