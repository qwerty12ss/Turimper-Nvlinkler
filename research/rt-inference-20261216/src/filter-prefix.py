from pathlib import Path
src=Path('src/test-b.cu').read_text()
s=src[:src.index('__global__ void truth')]+src[src.index('struct alignas(OPTIX'):src.index(' Params *par;')]+''' void init(){
'''+src[src.index('   CUcontext cu;'):src.index('   lut=alloc')]+' }\n};\n'
s=s.replace('"shared.h"','"filter.h"').replace('#include "split.h"','').replace('using T=lab13::Task;','').replace('__raygen__silu','__raygen__filter')
Path('build/fcommon.h').write_text(s)
