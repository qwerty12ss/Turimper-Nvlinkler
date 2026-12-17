from pathlib import Path
src=Path('src/masked.h').read_text()
a=src.index('    if(!masks['); b=src.index('    const int first=',a)
s=src[:a]+'''    const bool skip=!masks[(blockIdx.x-2)*4+warp];
'''+src[b:]
s=s.replace('if constexpr(BEFORE){','if (BEFORE&&!skip){')
i=s.index('    if(i0>=stride')
s=s[:i]+'''    if(skip){
       reinterpret_cast<float4*>(out+(lane/4)*stride+i0)[lane%4]=make_float4(0.f,0.f,0.f,0.f);
       return;
    }
'''+s[i:]
Path('src/masked16.h').write_text(s)
